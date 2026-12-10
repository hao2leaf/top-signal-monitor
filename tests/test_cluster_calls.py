import pandas as pd
import pytest

from mrna_monitor.call_addon import CallAddonReplay
from mrna_monitor.cluster_call_report import cluster_results, max_concurrent
from mrna_monitor.cluster_calls import replay_cluster_calls
from mrna_monitor.config import load_config
from mrna_monitor.earnings import EventCalendar
from mrna_monitor.path_options import sessions
from mrna_monitor.timed_calls import replay_timed_calls


def signal(day, cluster="2024-01-18"):
    return {"date": day, "level": 3, "signals": ["C1"], "cluster": cluster}


def market_with_quotes(monkeypatch, marks, *, opens=None, end="2024-03-22", fee=0.0):
    cfg = load_config()
    dates = sessions(2024)
    dates = dates[(dates >= "2024-01-02") & (dates <= end)]
    bars = pd.DataFrame(
        {"Open": 100.0, "High": 125.0, "Close": 100.0, "rv20": 0.3}, index=dates
    )
    for day, price in (opens or {}).items():
        if pd.Timestamp(day) in dates:
            bars.at[pd.Timestamp(day), "Open"] = price
    market = CallAddonReplay(bars, cfg)

    def quote(book, index, expiry, *, opening):
        day = str(market.days[index].date())
        session = "open" if opening else "close"
        k = round(book["strikes"][0], 2)
        assert market.days[index] <= expiry
        return (
            bars.Open.iat[index] if opening else bars.Close.iat[index],
            marks.get((k, day, session), 10.0),
            fee,
        )

    monkeypatch.setattr(market, "mark", quote)
    return market, dict(cfg["backtest"]["cluster_call"])


def test_t_plus_three_inclusive_deadline_and_own_exit_clock(monkeypatch):
    m, cfg = market_with_quotes(
        monkeypatch,
        {
            (103.0, "2024-01-23", "close"): 1.0,  # T+2.
            (103.0, "2024-01-24", "close"): 5.0,  # Equal to half.
            (103.0, "2024-01-25", "close"): 5.1,  # Below half only on a net basis.
            (103.0, "2024-01-26", "close"): 4.9,  # Seventh calendar day.
            (92.7, "2024-02-09", "close"): 14.0,  # Still under +150%.
            (92.7, "2024-02-12", "close"): 14.0,  # Add reaches age 14.
            (92.7, "2024-02-13", "open"): 9.0,
        },
        opens={"2024-01-29": 90.0},
        fee=0.5,
    )
    (base, add), _ = replay_cluster_calls(m, [signal("2024-01-18")], cfg)
    assert base["watch_from"] == pd.Timestamp("2024-01-24")
    assert base["watch_until"] == add["buy_signal"] == pd.Timestamp("2024-01-26")
    assert add["entry"] == pd.Timestamp("2024-01-29") and add[
        "strike"
    ] == pytest.approx(92.7)
    assert add["drop_mid_fraction"] == pytest.approx(0.49)
    assert (base["expiry"], add["expiry"]) == (
        pd.Timestamp("2024-02-08"),
        pd.Timestamp("2024-02-15"),
    )
    assert add["sell_signal"] == add["regular_from"] == pd.Timestamp("2024-02-12")
    assert add["exit"] == pd.Timestamp("2024-02-13") and add["roi"] == pytest.approx(
        8.5 / 10.5 - 1
    )


def test_long_weekend_does_not_extend_first_week(monkeypatch):
    m, cfg = market_with_quotes(
        monkeypatch,
        {
            (103.0, "2024-01-10", "close"): 1.0,
            (103.0, "2024-01-16", "close"): 4.0,
        },
    )
    (base,), _ = replay_cluster_calls(m, [signal("2024-01-05", "2024-01-05")], cfg)
    assert base["entry"] == pd.Timestamp("2024-01-08")
    assert base["watch_until"] == pd.Timestamp("2024-01-15")  # Exchange holiday.
    assert base["exit"] == base["expiry"] and base["exit_session"] == "开盘"


def test_unfilled_same_close_breach_transfers_to_new_leg_and_resets_both_clocks(
    monkeypatch,
):
    m, cfg = market_with_quotes(
        monkeypatch,
        {
            (103.0, "2024-01-24", "close"): 4.0,
            (103.0, "2024-01-25", "close"): 2.0,  # Old base never regains eligibility.
            (113.3, "2024-01-29", "close"): 1.0,
            (113.3, "2024-01-30", "close"): 4.0,
        },
        opens={"2024-01-25": 110.0, "2024-01-31": 95.0},
    )
    events = [signal("2024-01-18"), signal("2024-01-24")]
    (base, newer, add), log = replay_cluster_calls(m, events, cfg)
    assert log[1]["superseded_drop"] == pytest.approx(0.4)
    assert log[1]["new_can_add"] and not log[1]["used_at_close"]
    assert log[1]["retired_eligibility"] == base["signal"]
    assert newer["watch_from"] == add["buy_signal"] == pd.Timestamp("2024-01-30")
    assert newer["watch_until"] == pd.Timestamp("2024-02-01")
    assert add["signal"] == newer["signal"] and add["entry"] == pd.Timestamp(
        "2024-01-31"
    )
    assert add["expiry"] == pd.Timestamp("2024-02-21") and add[
        "strike"
    ] == pytest.approx(97.85)
    assert base["exit"] > add["entry"] and max_concurrent([base, newer, add]) == 3
    fixed, _ = replay_cluster_calls(
        m, events, {**cfg, "restart_window_on_new_entry": False}
    )
    assert len(fixed) == 2 and fixed[1]["watch_until"] == pd.Timestamp("2024-01-26")


def test_filled_add_survives_two_rotations_and_uses_the_only_cluster_slot(monkeypatch):
    m, cfg = market_with_quotes(
        monkeypatch,
        {
            (103.0, "2024-01-24", "close"): 4.0,
            (103.0, "2024-01-26", "open"): 8.0,
            (108.15, "2024-01-31", "close"): 1.0,
            (108.15, "2024-02-02", "open"): 6.0,
        },
        opens={"2024-01-25": 110.0, "2024-01-26": 105.0},
    )
    dates = ["2024-01-18", "2024-01-25", "2024-02-01"]
    (first, add, second, third), log = replay_cluster_calls(
        m, [signal(x) for x in dates], cfg
    )
    assert first["exit"] == second["entry"] == pd.Timestamp("2024-01-26")
    assert second["exit"] == third["entry"] == pd.Timestamp("2024-02-02")
    assert first["reason"] == second["reason"] == "同簇换仓"
    assert add["exit"] == add["expiry"] == pd.Timestamp("2024-02-15")
    assert first["roi"] == pytest.approx(-0.2) and second["roi"] == pytest.approx(-0.4)
    assert all(t["live_extra"] == dates[0] and not t["new_can_add"] for t in log[1:])
    assert "watch_from" not in second and "watch_from" not in third


def test_natural_exit_and_rotation_share_one_open_without_double_sale(monkeypatch):
    m, cfg = market_with_quotes(
        monkeypatch,
        {
            (103.0, "2024-01-24", "close"): 4.0,
            (103.0, "2024-01-25", "close"): 26.0,
            (103.0, "2024-01-26", "open"): 8.0,
        },
        opens={"2024-01-25": 110.0, "2024-01-26": 105.0},
    )
    (first, add, second), log = replay_cluster_calls(
        m, [signal("2024-01-18"), signal("2024-01-25")], cfg
    )
    assert first["reason"] == "提前止盈" and first["exit"] == second["entry"]
    assert first["roi"] == pytest.approx(-0.2) and add["exit"] > first["exit"]
    assert log[1]["replaced"] is None and not log[1]["new_can_add"]


def test_no_fill_or_profit_booking_before_the_following_open(monkeypatch):
    m, cfg = market_with_quotes(
        monkeypatch, {(103.0, "2024-01-24", "close"): 4.0}, end="2024-01-24"
    )
    legs, _ = replay_cluster_calls(m, [signal("2024-01-18")], cfg)
    base, add = legs
    assert add["scheduled_buy"] == pd.Timestamp("2024-01-25") and add["entry"] is None
    cal = EventCalendar(load_config()["path_study"], [])
    (summary,) = cluster_results(legs, cal)
    assert summary["adds"] == 0 and summary["roi"] is None
    assert summary["debit_usd"] == 100 * base["debit"] and summary["pnl_usd"] == 0


def test_oldest_open_base_rotates_and_closed_add_does_not_restore_slot(monkeypatch):
    m, cfg = market_with_quotes(
        monkeypatch,
        {
            (113.3, "2024-01-30", "close"): 4.0,
            (97.85, "2024-01-31", "close"): 26.0,
            (108.15, "2024-02-08", "close"): 1.0,
        },
        opens={"2024-01-25": 110.0, "2024-01-31": 95.0, "2024-02-02": 105.0},
    )
    days = ["2024-01-18", "2024-01-24", "2024-02-01"]
    (a, b, added, c), log = replay_cluster_calls(m, [signal(x) for x in days], cfg)
    assert added["exit"] == pd.Timestamp("2024-02-01") and log[-1]["live_extra"] == ""
    assert (
        a["exit"] == c["entry"] == pd.Timestamp("2024-02-02")
        and a["reason"] == "同簇换仓"
    )
    assert b["exit"] > c["entry"] and not log[-1]["new_can_add"]


def test_one_add_per_cluster_and_duplicate_signals_rejected(monkeypatch):
    m, cfg = market_with_quotes(
        monkeypatch,
        {
            (103.0, "2024-01-24", "close"): 4.0,
            (103.0, "2024-03-06", "close"): 4.0,
        },
    )
    dates = [signal("2024-01-18"), signal("2024-02-29", "2024-02-29")]
    legs, _ = replay_cluster_calls(m, dates, cfg)
    assert [(p["cluster"], p["leg"]) for p in legs] == [
        ("2024-01-18", "信号仓"),
        ("2024-01-18", "补仓"),
        ("2024-02-29", "信号仓"),
        ("2024-02-29", "补仓"),
    ]
    with pytest.raises(ValueError, match="Duplicate L3"):
        replay_cluster_calls(m, [dates[0], dates[0]], cfg)


def test_timed_add_survives_early_base_exit_and_rolls_holiday_forward(monkeypatch):
    market, _ = market_with_quotes(
        monkeypatch,
        {
            (103.0, "2024-01-09", "close"): 27.0,
            (92.7, "2024-01-29", "close"): 14.0,
            (92.7, "2024-01-30", "close"): 14.0,
            (92.7, "2024-01-31", "open"): 9.0,
        },
        opens={"2024-01-16": 90.0},
        fee=0.5,
    )
    settings = load_config()["backtest"]["timed_call"]
    (base, add), (decision,) = replay_timed_calls(
        market, [signal("2024-01-05")], settings
    )
    assert base["entry"] == pd.Timestamp("2024-01-08")
    assert base["exit"] == pd.Timestamp("2024-01-10")
    assert add["entry"] == decision["planned_add"] == pd.Timestamp("2024-01-16")
    assert add["strike"] == pytest.approx(92.7)
    assert (base["expiry"], add["expiry"]) == (
        pd.Timestamp("2024-01-26"),
        pd.Timestamp("2024-02-02"),
    )
    assert decision["first_eligible"] == pd.Timestamp("2024-01-22")
    assert add["sell_signal"] == add["regular_from"] == pd.Timestamp("2024-01-30")
    assert add["exit"] == pd.Timestamp("2024-01-31") and add["roi"] == pytest.approx(
        8.5 / 10.5 - 1
    )


def test_timed_signal_lockout_ignores_add_and_t1_to_t3_across_clusters(monkeypatch):
    market, _ = market_with_quotes(
        monkeypatch,
        {(103.0, "2024-02-02", "open"): 8.0},
        opens={"2024-01-26": 105.0, "2024-02-02": 110.0, "2024-02-09": 95.0},
    )
    settings = load_config()["backtest"]["timed_call"]
    dates = [
        "2024-01-18",
        "2024-01-22",
        "2024-01-26",
        "2024-01-29",
        "2024-01-30",
        "2024-01-31",
        "2024-02-01",
        "2024-02-05",
        "2024-02-12",
    ]
    (first, old_add, second, new_add), audit = replay_timed_calls(
        market, [signal(d, d) for d in reversed(dates)], settings
    )
    assert [str(d["signal"].date()) for d in audit if d["accepted"]] == [
        dates[0],
        dates[6],
    ]
    assert [row["action"] for row in audit[1:6]] == [
        "前首仓尚未到补仓日",
        "补仓当日",
        "补仓后第1个交易日",
        "补仓后第2个交易日",
        "补仓后第3个交易日",
    ]
    assert all(
        row["prior_first_eligible"] == pd.Timestamp("2024-02-01") for row in audit[1:7]
    )
    assert first["sell_signal"] == pd.Timestamp("2024-02-01")
    assert first["exit"] == second["entry"] == pd.Timestamp("2024-02-02")
    assert first["reason"] == "新信号换仓" and first["roi"] == pytest.approx(-0.2)
    assert (
        old_add["entry"] == pd.Timestamp("2024-01-26")
        and old_add["exit"] == old_add["expiry"]
    )
    assert old_add["exit"] > new_add["entry"] == pd.Timestamp("2024-02-09")
    assert second["strike"] == pytest.approx(113.30) and new_add[
        "strike"
    ] == pytest.approx(97.85)
    assert new_add["expiry"] == pd.Timestamp("2024-02-29")
    assert audit[-1]["action"] == "补仓后第1个交易日"


def test_timed_add_exit_does_not_release_lockout_or_double_sell_at_rotation(
    monkeypatch,
):
    market, _ = market_with_quotes(
        monkeypatch,
        {
            (108.15, "2024-01-26", "close"): 26.0,
            (103.0, "2024-02-01", "close"): 26.0,
        },
        opens={"2024-01-26": 105.0},
    )
    settings = load_config()["backtest"]["timed_call"]
    events = [signal(d) for d in ("2024-01-18", "2024-01-31", "2024-02-01")]
    (first, old_add, second, new_add), audit = replay_timed_calls(
        market, events, settings
    )
    assert old_add["exit"] == pd.Timestamp("2024-01-29")
    assert not audit[1]["accepted"] and audit[2]["accepted"]
    assert audit[2]["action"] == "前首仓原定同一开盘卖出"
    assert first["reason"] == "提前止盈" and first["exit"] == second["entry"]
    assert new_add["entry"] == second["entry"] + pd.Timedelta(days=7)


@pytest.mark.parametrize("end, count", [("2024-01-18", 1), ("2024-01-25", 2)])
def test_timed_add_pending_at_cutoff_has_no_unobserved_fill(monkeypatch, end, count):
    market, _ = market_with_quotes(
        monkeypatch, {(103.0, "2024-01-19", "close"): 26.0}, end=end
    )
    cfg = load_config()
    legs, (decision,) = replay_timed_calls(
        market, [signal("2024-01-18")], cfg["backtest"]["timed_call"]
    )
    assert len(legs) == count and decision["planned_add"] == pd.Timestamp("2024-01-26")
    assert (
        legs[-1]["entry"] is None
        and legs[-1]["exit"] is None
        and "pnl_usd" not in legs[-1]
    )
    if count == 2:
        assert legs[0]["exit"] == pd.Timestamp("2024-01-22")
        assert legs[-1]["scheduled_buy"] == decision["planned_add"]
    (group,) = cluster_results(legs, EventCalendar(cfg["path_study"], []))
    assert group["status"] == "在途或持仓" and group["roi"] is None


def test_timed_rejection_does_not_restart_clock_and_pending_rotation_waits_for_open(
    monkeypatch,
):
    market, _ = market_with_quotes(monkeypatch, {}, end="2024-02-01")
    settings = load_config()["backtest"]["timed_call"]
    events = [signal(d) for d in ("2024-01-18", "2024-01-31", "2024-02-01")]
    (first, old_add, next_base), audit = replay_timed_calls(market, events, settings)
    assert audit[1]["accepted"] is False and audit[2]["accepted"] is True
    assert (
        first["scheduled_sell"]
        == next_base["scheduled_buy"]
        == pd.Timestamp("2024-02-02")
    )
    assert first["exit"] is None and next_base["entry"] is None
    assert (
        old_add["entry"] == pd.Timestamp("2024-01-26")
        and old_add["scheduled_sell"] is None
    )
    assert next_base["planned_add"] == pd.Timestamp("2024-02-09")
    assert replay_timed_calls(market, [], settings) == ([], [])
    with pytest.raises(ValueError, match="Duplicate"):
        replay_timed_calls(market, [events[0], events[0]], settings)
