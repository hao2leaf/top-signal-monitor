import pandas as pd
import pytest

from mrna_monitor.call_addon import CallAddonReplay
from mrna_monitor.config import load_config
from mrna_monitor.path_options import sessions
from mrna_monitor.r1a_analysis import timing
from mrna_monitor.round_calls import replay_rounds


def fixture_market(monkeypatch, end, failed=()):
    cfg = load_config()
    dates = sessions(2024)
    bars = pd.DataFrame(
        {"Open": 100.0, "Close": 100.0, "rv20": 0.3}, index=dates[dates <= end]
    )
    market = CallAddonReplay(bars, cfg)

    def mark(book, index, expiry, *, opening):
        return (
            100.0,
            (0.0 if opening and str(dates[index].date()) in failed else 10.0),
            0.0,
        )

    monkeypatch.setattr(market, "mark", mark)
    return market, cfg["backtest"]["timed_call"]


def run(market, settings, days):
    return replay_rounds(
        market, [{"date": d, "signals": ["C1"], "cluster": d} for d in days], settings
    )


def test_replacement_and_two_independent_adds_then_lock_until_last_opening_exit(
    monkeypatch,
):
    market, settings = fixture_market(monkeypatch, "2024-03-15")
    days = [
        "2024-01-02",
        "2024-01-16",
        "2024-01-17",
        "2024-01-31",
        "2024-02-13",
        "2024-02-14",
    ]
    legs, audit = run(market, settings, days)
    assert [(d["accepted"], d["round"]) for d in audit] == [
        (True, 1),
        (False, 1),
        (True, 1),
        (False, 1),
        (False, 1),
        (True, 2),
    ]
    a, b, c, d = legs[:4]
    assert a["exit"] == c["entry"] == pd.Timestamp("2024-01-18")
    assert a["reason"] == "新信号换仓"
    assert b["entry"] == pd.Timestamp("2024-01-10") and b["exit"] > a["exit"]
    assert d["entry"] == pd.Timestamp("2024-01-25") and d["exit"] == pd.Timestamp(
        "2024-02-14"
    )
    assert audit[3]["prior_first_eligible"] == pd.Timestamp("2024-01-31")
    assert legs[4]["role"] == "轮首"


def test_failed_replacement_does_not_consume_slot_or_order_an_add(monkeypatch):
    market, settings = fixture_market(monkeypatch, "2024-02-29", failed={"2024-01-18"})
    legs, audit = run(market, settings, ["2024-01-02", "2024-01-17", "2024-01-18"])
    assert [d["filled"] for d in audit] == [True, False, True]
    assert [p["status"] for p in legs if p["signal"] == pd.Timestamp("2024-01-17")] == [
        "未成交"
    ]
    assert legs[-1]["leg"] == "补仓" and legs[-1]["round"] == 1


def test_orders_at_cutoff_remain_pending_without_future_fills(monkeypatch):
    market, settings = fixture_market(monkeypatch, "2024-01-17")
    legs, audit = run(market, settings, ["2024-01-02", "2024-01-17"])
    assert audit[-1]["accepted"] and not audit[-1]["filled"]
    assert len(legs) == 3 and legs[-1]["entry"] is None
    assert legs[0]["exit"] is None and legs[0]["scheduled_sell"] == pd.Timestamp(
        "2024-01-18"
    )


def test_confirmed_mail_uses_same_once_per_round_cap(monkeypatch):
    from mrna_monitor.l3_mail import closing_mail

    cfg = load_config()
    dates = sessions(2024)
    sample = pd.DataFrame(
        {"Open": 100.0, "Close": 100.0, "rv20": 0.3}, index=dates[dates <= "2024-01-31"]
    )
    monkeypatch.setattr(
        CallAddonReplay,
        "mark",
        lambda self, book, i, expiry, opening: (100.0, 10.0, 0.0),
    )
    state = {
        "signal_log": [
            {"status": "triggered", "signal": "C1", "date": d}
            for d in ("2024-01-02", "2024-01-17")
        ],
        "l3_mail_clock": {"ordinal": 1, "last": "2024-01-17", "cluster": "2024-01-17"},
    }
    item = closing_mail(state, sample, cfg, ["C2"], "", lambda *args: None)
    assert item["route"] == "digest" and "本轮已换入一次" in item["single_status"]


def test_complete_forward_windows_exclude_signal_high_and_partial_tail():
    dates = pd.bdate_range("2024-01-02", periods=20)
    frame = pd.DataFrame(
        {
            "Close": 100.0,
            "Open": 100.0,
            "High": 102.0,
            "sma200": 90.0,
            "distance60": 0.20,
        },
        index=dates,
    )
    frame.at[dates[0], "High"] = 999
    frame.at[dates[5], "High"] = 111
    frame.at[dates[6], "High"] = 123
    events = [
        {
            "date": str(d.date()),
            "level": 3,
            "head": True,
            "codes": "C1",
            "cluster": str(d.date()),
        }
        for d in dates[[0, -2]]
    ]
    stats, details, _ = timing(frame, events, 0.15)
    assert [v["完整信号"] for v in stats] == [1, 1, 1]
    assert [v["信号中位(%)"] for v in stats] == pytest.approx([11, 23, 23])
    assert pd.isna(details.iloc[-1]["5日最高涨幅(%)"])
