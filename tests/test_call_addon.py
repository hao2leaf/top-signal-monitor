import pandas as pd
import pytest

from mrna_monitor.call_addon import OPEN_ONLY, PRIMARY, CallAddonReplay, Scenario
from mrna_monitor.config import load_config
from mrna_monitor.earnings import EventCalendar
from mrna_monitor.open_calls import post_exit
from mrna_monitor.path_options import sessions


def fixture_market(end="2024-03-08"):
    cfg = load_config()
    idx = sessions(2024)
    idx = idx[(idx >= "2024-01-05") & (idx <= end)]
    bars = pd.DataFrame({"Open": 100.0, "Close": 100.0, "rv20": 0.3}, index=idx)
    if "2024-01-18" in idx:
        bars.loc["2024-01-18", "Open"] = 110.0
    return CallAddonReplay(bars, cfg), EventCalendar(cfg["path_study"], [])


def signal(day):
    return {"date": day, "cluster": "2024-01-05", "signals": ["C1"]}


def set_marks(monkeypatch, market, prices, fee=0.0):
    def mark(book, index, expiry, *, opening):
        date = str(market.days[index].date())
        strike = round(book["strikes"][0], 2)
        spot = market.frame["Open" if opening else "Close"].iat[index]
        return (
            spot,
            prices.get((strike, date, "open" if opening else "close"), 10.0),
            fee,
        )

    monkeypatch.setattr(market, "mark", mark)


def paths():
    return {
        (103.0, "2024-01-12", "close"): 1.0,  # Before week one.
        (103.0, "2024-01-16", "close"): 5.0,  # At half; a strict breach is required.
        (103.0, "2024-01-17", "close"): 4.0,
        (103.0, "2024-01-23", "close"): 12.0,
        (103.0, "2024-01-24", "open"): 9.0,
        (113.3, "2024-01-19", "close"): 12.0,
        (113.3, "2024-02-01", "close"): 12.0,
        (113.3, "2024-02-02", "open"): 11.0,
    }


def test_breach_window_next_open_new_strike_independent_clocks(monkeypatch):
    m, cal = fixture_market()
    set_marks(monkeypatch, m, paths())
    combined, legs = m.run([signal("2024-01-05")], Scenario(PRIMARY), cal)
    first, extra = legs
    assert first["drop_date"] == pd.Timestamp("2024-01-17")
    assert (first["expiry"], extra["expiry"]) == (
        pd.Timestamp("2024-01-26"),
        pd.Timestamp("2024-02-02"),
    )
    assert (extra["entry"], extra["strike"]) == (
        pd.Timestamp("2024-01-18"),
        pytest.approx(113.3),
    )
    assert first["sell_signal"] == pd.Timestamp("2024-01-23") and first[
        "exit"
    ] == pd.Timestamp("2024-01-24")
    assert first["signal_roi"] == pytest.approx(0.2) and first["roi"] == pytest.approx(
        -0.1
    )
    assert extra["regular_from"] == extra["sell_signal"] == pd.Timestamp("2024-02-01")
    assert (
        extra["exit"] == pd.Timestamp("2024-02-02") and extra["exit_session"] == "开盘"
    )
    assert (
        len(legs) == 2
        and combined[0]["debit_usd"] == 2000
        and combined[0]["pnl_usd"] == 0
    )


def test_strict_early_profit_and_sale_after_overnight_gap(monkeypatch):
    m, cal = fixture_market()
    set_marks(
        monkeypatch,
        m,
        {
            (103.0, "2024-01-08", "close"): 25.0,
            (103.0, "2024-01-09", "close"): 25.1,
            (103.0, "2024-01-10", "open"): 8.0,
        },
    )
    _, (leg,) = m.run([signal("2024-01-05")], Scenario(PRIMARY), cal)
    assert leg["sell_signal"] == pd.Timestamp("2024-01-09") and leg[
        "exit"
    ] == pd.Timestamp("2024-01-10")
    assert leg["roi"] == pytest.approx(-0.2) and leg["drop_date"] is None


def test_drop_at_day_fourteen_cannot_add_and_expiry_is_settled(monkeypatch):
    m, cal = fixture_market()
    set_marks(
        monkeypatch,
        m,
        {(103.0, "2024-01-22", "close"): 1.0, (103.0, "2024-01-26", "close"): 13.0},
    )
    _, (leg,) = m.run([signal("2024-01-05")], Scenario(PRIMARY), cal)
    assert leg["sell_signal"] is None and leg["drop_date"] is None
    assert (
        leg["exit"] == leg["expiry"]
        and leg["exit_session"] == "收盘"
        and leg["roi"] == pytest.approx(0.3)
    )


def test_new_signal_waits_for_both_legs_can_reenter_after_sale_at_same_open(
    monkeypatch,
):
    m, cal = fixture_market()
    set_marks(monkeypatch, m, paths())
    dates = ["2024-01-05", "2024-01-24", "2024-02-01"]
    groups, _ = m.run([signal(x) for x in dates], Scenario(PRIMARY), cal)
    assert [g["status"] for g in groups] == ["已平仓", "同簇跳过", "已平仓"]
    assert groups[1]["blocked_by"] == pd.Timestamp(dates[0])
    assert groups[2]["scheduled_entry"] == pd.Timestamp("2024-02-02")
    control, _ = m.run([signal(x) for x in dates], Scenario("control", add=False), cal)
    assert control[1]["status"] == "已平仓"


def test_missing_next_open_is_pending_and_never_filled_from_the_signal_close(
    monkeypatch,
):
    m, cal = fixture_market("2024-01-17")
    set_marks(monkeypatch, m, paths())
    (group,), (first, extra) = m.run([signal("2024-01-05")], Scenario(PRIMARY), cal)
    assert (
        extra["status"] == "待开盘买入"
        and extra["entry"] is None
        and not group["added"]
    )
    assert group["roi"] is None and group["debit_usd"] == 1000
    set_marks(monkeypatch, m, {(103.0, "2024-01-17", "close"): 26.0})
    (group,), (first,) = m.run([signal("2024-01-05")], Scenario(PRIMARY), cal)
    assert first["status"] == "待开盘卖出" and first["scheduled_sell"] == pd.Timestamp(
        "2024-01-18"
    )
    assert first["exit"] is None and group["roi"] is None


def test_net_drawdown_and_premium_drawdown_are_distinct(monkeypatch):
    m, cal = fixture_market()
    set_marks(monkeypatch, m, {(103.0, "2024-01-16", "close"): 5.2}, fee=0.5)
    _, plain = m.run([signal("2024-01-05")], Scenario(PRIMARY), cal)
    _, net = m.run([signal("2024-01-05")], Scenario("net", net_drawdown=True), cal)
    assert (
        len(plain) == 1
        and len(net) == 2
        and net[0]["drop_date"] == pd.Timestamp("2024-01-16")
    )


def test_expiry_open_has_time_value_and_only_uses_yesterdays_volatility():
    m, _ = fixture_market()
    idx = m.days.get_loc(pd.Timestamp("2024-01-26"))
    expiry = m.days[idx]
    book = {**m.book_terms, "strikes": [100.0]}
    _, op, _ = m.mark(book, idx, expiry, opening=True)
    _, cl, _ = m.mark(book, idx, expiry, opening=False)
    assert op > 0 and cl == 0
    m.frame.loc[expiry, "rv20"] = 3.0
    assert m.mark(book, idx, expiry, opening=True)[1] == op


def test_same_group_roi_weights_actual_debits(monkeypatch):
    m, cal = fixture_market()
    prices = paths()
    prices[(113.3, "2024-01-18", "open")] = 20.0
    prices[(113.3, "2024-02-01", "close")] = 30.0
    prices[(113.3, "2024-02-02", "open")] = 22.0
    set_marks(monkeypatch, m, prices)
    (group,), legs = m.run([signal("2024-01-05")], Scenario(PRIMARY), cal)
    assert len(legs) == 2 and group["debit_usd"] == 3000 and group["pnl_usd"] == 100
    assert group["roi"] == pytest.approx(100 / 3000)


def test_forced_expiry_uses_open_and_releases_cluster_at_that_open(monkeypatch):
    m, cal = fixture_market()
    set_marks(
        monkeypatch,
        m,
        {(103.0, "2024-01-26", "open"): 5.0, (103.0, "2024-01-26", "close"): 31.0},
    )
    # The old contract must already be sold before its expiration close can be read.
    underlying_mark = m.mark

    def guard(book, index, expiry, *, opening):
        assert not (
            m.days[index] == expiry == pd.Timestamp("2024-01-26") and not opening
        )
        return underlying_mark(book, index, expiry, opening=opening)

    monkeypatch.setattr(m, "mark", guard)
    campaigns, (first, second) = m.run(
        [signal("2024-01-05"), signal("2024-01-25")], OPEN_ONLY, cal
    )
    assert all(g["status"] == "已平仓" for g in campaigns)
    assert (
        first["exit"]
        == first["expiry"]
        == second["entry"]
        == pd.Timestamp("2024-01-26")
    )
    assert first["reason"] == "到期日开盘" and first["exit_session"] == "开盘"
    assert first["sell_signal"] is None and first["roi"] == pytest.approx(-0.5)


def test_prior_profit_signal_sold_on_expiry_open_keeps_its_reason(monkeypatch):
    m, cal = fixture_market()
    set_marks(
        monkeypatch,
        m,
        {(103.0, "2024-01-25", "close"): 12.0, (103.0, "2024-01-26", "open"): 8.0},
    )
    _, (leg,) = m.run([signal("2024-01-05")], OPEN_ONLY, cal)
    assert leg["sell_signal"] == pd.Timestamp("2024-01-25")
    assert leg["exit"] == leg["expiry"] == pd.Timestamp("2024-01-26")
    assert leg["reason"] == "满14天后盈利" and leg["roi"] == pytest.approx(-0.2)


def stock_path(m, exit_day="2024-01-22"):
    m.frame["High"] = m.frame[["Open", "Close"]].max(axis=1)
    return {
        "entry": pd.Timestamp("2024-01-08"),
        "exit": pd.Timestamp(exit_day),
        "expiry": pd.Timestamp("2024-01-26"),
        "entry_spot": 100.0,
        "exit_spot": 100.0,
        "strike": 103.0,
        "debit": 5.25,
        "entry_mid": 5.0,
    }


def test_peak_window_ties_benchmarks_and_first_available_later_open():
    m, _ = fixture_market()
    leg = stock_path(m)
    m.frame.loc["2024-01-19", "High"] = 140
    m.frame.loc[["2024-01-22", "2024-01-23"], "High"] = 124
    m.frame.loc["2024-01-26", ["Open", "High"]] = [121, 122]
    m.frame.loc["2024-01-29", ["Open", "High"]] = [300, 300]
    result = post_exit(m, leg)
    assert result["peak_day"] == result["exit_day"] == 14
    assert (
        result["peak_date"] == pd.Timestamp("2024-01-22") and result["peak_spot"] == 124
    )
    assert result["above_exit"] and not result["new_high_since_entry"]
    assert (
        result["peak_stock_from_entry"]
        == result["peak_stock_from_exit"]
        == pytest.approx(0.24)
    )
    assert result["later_open_day"] == 18 and result["later_open_date"] == pd.Timestamp(
        "2024-01-26"
    )
    assert result["later_open_stock_from_exit"] == pytest.approx(0.21)
    assert (
        result["peak_net_time_low"]
        <= result["peak_net_roi"]
        <= result["peak_net_time_high"]
    )
    assert result["peak_premium_gain"] == pytest.approx(result["peak_mid"] / 5 - 1)
    assert result["peak_net_roi"] == pytest.approx(
        max(0, result["peak_mid"] - max(0.1, result["peak_mid"] * 0.05)) / 5.25 - 1
    )
    m.frame.at[pd.Timestamp("2024-01-22"), "rv20"] = 9.0
    assert post_exit(m, leg)["peak_mid"] == result["peak_mid"]


def test_expiry_intraday_observation_has_no_later_open_and_uses_known_high_price():
    m, _ = fixture_market()
    leg = stock_path(m, "2024-01-26")
    day = leg["expiry"]
    m.frame.loc[day, ["Open", "High", "Close"]] = [100.0, 117.0, 117.0]
    result = post_exit(m, leg)
    assert not result["early_exit"] and result["peak_day"] == result["exit_day"] == 18
    assert result["peak_time_basis"] == "收盘已有同价"
    assert result["peak_mid"] == pytest.approx(14.0) and "later_open_date" not in result
    assert result["peak_net_time_high"] == result["peak_net_time_low"]
    m.frame.loc[day, ["Open", "High", "Close"]] = [100.0, 100.0, 85.0]
    result = post_exit(m, leg)
    assert not result["above_exit"] and not result["new_high_since_entry"]
    assert result["peak_time_basis"] == "开盘已有同价"


def test_pending_expiry_is_not_filled_or_reported_as_a_complete_peak(monkeypatch):
    m, cal = fixture_market("2024-01-25")
    set_marks(monkeypatch, m, {})
    _, (pending,) = m.run([signal("2024-01-05")], OPEN_ONLY, cal)
    assert pending["exit"] is None and pending["status"] == "待开盘卖出"
    assert pending["scheduled_sell"] == pd.Timestamp("2024-01-26")
    partial = post_exit(m, stock_path(m))
    assert partial["observation"] == "数据尚未覆盖到期日" and "peak_spot" not in partial
