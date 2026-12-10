"""Boundary and chronology regressions for the offline strategy comparison."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from mrna_monitor.config import load_config
from mrna_monitor.path_options import sessions
from mrna_monitor.variant_calls import (
    Market,
    Variant,
    decide_exit,
    entry_plan,
    listed_expiries,
    rounded_strike,
    simulate,
)
from mrna_monitor.variant_metrics import drawdown, neighbor_map, score


def example_market():
    cfg = load_config()
    days = sessions(2024)
    days = days[(days >= "2024-01-02") & (days <= "2024-03-22")]
    frame = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 102.0,
            "Low": 95.0,
            "Close": 100.0,
            "atr14": 3.0,
            "sma20": 100.0,
            "rv20": 0.3,
        },
        index=days,
    )
    return Market(frame, cfg, 1.2)


def event(day):
    return {"signal": pd.Timestamp(day), "cluster": pd.Timestamp(day), "codes": "C1"}


def test_monthly_holiday_and_weekly_stop_at_or_before_target():
    days = sessions(2025)
    m = listed_expiries(days, days[0], days[-1], "monthly")
    w = listed_expiries(days, days[0], days[-1], "weekly")
    assert pd.Timestamp("2025-04-17") in m and pd.Timestamp("2025-04-18") not in w
    assert m[
        m.searchsorted(pd.Timestamp("2025-04-16"), side="right") - 1
    ] == pd.Timestamp("2025-03-21")
    assert w[
        w.searchsorted(pd.Timestamp("2025-04-16"), side="right") - 1
    ] == pd.Timestamp("2025-04-11")
    assert rounded_strike(102.5, 1.0, 5.0) == 105.0


def test_structural_breach_latches_until_the_planned_add_and_uses_following_open():
    m = example_market()
    m.close[m.days.get_loc("2024-01-10")] = 95.0  # Touch is allowed.
    m.close[m.days.get_loc("2024-01-11")] = 94.0
    m.close[m.days.get_loc("2024-01-12")] = 100.0  # Recovery does not reopen the order.
    case = Variant("A", stop="low", add="stop")
    legs, decisions = simulate(m, case, [event("2024-01-05"), event("2024-01-16")])
    assert len(legs) == 1 and not decisions[1]["accepted"]
    assert legs[0]["sell_signal"] == pd.Timestamp("2024-01-11")
    assert legs[0]["exit"] == pd.Timestamp("2024-01-12")
    assert legs[0]["reason"] == "结构止损"
    m.sma[m.days.get_loc("2024-01-12")] = 101.0
    m.close[m.days.get_loc("2024-01-11")] = 100.0
    assert len(simulate(m, case, [event("2024-01-05")])[0]) == 2
    assert (
        len(simulate(m, replace(case, add="stop_sma20"), [event("2024-01-05")])[0]) == 1
    )
    assert m.threshold("atr", m.days.get_loc("2024-01-05")) == 95.5


def test_no_add_accepts_the_exact_nth_session_close():
    m = example_market()
    for delay in (5, 10):
        e = m.days.get_loc("2024-01-08")
        dates = ["2024-01-05", m.days[e + delay - 1], m.days[e + delay]]
        _, audit = entry_plan(
            m, Variant("C", add="none", cooldown=delay), [event(d) for d in dates]
        )
        assert [r["accepted"] for r in audit] == [True, False, True]


def test_c2_pays_for_third_call_even_when_profit_alone_is_insufficient(monkeypatch):
    m = example_market()
    case = Variant(
        "C",
        "weekly",
        45,
        1.0,
        5.0,
        stop="low",
        add="after_first_profit",
        target=0.5,
        runner=3.0,
        activation=2.0,
        drop=0.6,
    )

    def quotes(i, expiry, strikes, opening):
        day = m.days[i]
        if day == pd.Timestamp("2024-01-08") and not opening:
            return 16.0, 0.0, 0.0, 0.0
        if day == pd.Timestamp("2024-01-09") and opening:
            return 11.0, 0.0, 0.0, 0.0
        return 10.0, 0.0, 0.0, 0.0

    monkeypatch.setattr(m, "prices", quotes)
    legs, log = simulate(m, case, [event("2024-01-05")])
    assert [p["leg"] for p in legs] == ["信号仓", "跑利润仓", "补仓"]
    assert legs[0]["pnl_usd"] == pytest.approx(100.0) and legs[2]["debit"] == 10.0
    assert legs[2]["entry"] == pd.Timestamp("2024-01-16")  # MLK holiday.
    assert log[0]["add_action"] == "买入补仓"


def test_profit_thresholds_trail_and_time_are_per_leg():
    eng = SimpleNamespace(
        hold=14, early_profit=1.5, v=load_config()["backtest"]["variants"]
    )
    c = Variant("C", target=0.5, runner=2.0, activation=0.6, drop=0.4)
    assert decide_exit(c, eng, "信号仓", 2, 0.5, 0.5, 0, 0, False) is None
    assert decide_exit(c, eng, "跑利润仓", 2, 0.20, 0.6, 0, 0, False) == "回落止盈"
    assert decide_exit(c, eng, "跑利润仓", 25, -0.5, 0.2, 0, 0, False) == "时间止损"
    assert decide_exit(c, eng, "信号仓", 25, -0.5, 0.2, 0, 0, False) is None
    assert decide_exit(c, eng, "跑利润仓", 25, 3.0, 3.0, 0, 0, True) == "结构止损"
    b = Variant("B", target=0.8)
    assert decide_exit(b, eng, "信号仓", 13, 0.8, 1.0, 0, 0, False) is None
    assert decide_exit(b, eng, "信号仓", 14, 0.001, 1.0, 0, 0, False) == "满14天后盈利"
    assert decide_exit(b, eng, "补仓", 21, -0.5, 0.2, 0, 0, False) == "时间止损"
    d = Variant("D", target=0.75)
    assert decide_exit(d, eng, "信号仓", 3, -0.1, 0.1, 7.5, 10, False) == "价差目标止盈"


def test_spread_charges_both_legs_and_expiry_is_an_open(monkeypatch):
    m = example_market()

    def quotes(i, expiry, k, opening):
        if m.days[i] >= pd.Timestamp("2024-01-12"):
            return (12.0, 0.6) if k == 100.0 else (4.0, 0.2)
        return (4.0, 0.2) if k == 100.0 else (1.0, 0.1)

    monkeypatch.setattr(m, "single_quote", quotes)
    case = Variant("D", "weekly", 35, stop="low", add="stop", width=0.1, target=0.75)
    rows, _ = simulate(m, case, [event("2024-01-05")])
    first = rows[0]
    assert first["debit"] == pytest.approx(3.30)
    assert first["proceeds"] == pytest.approx(7.2)
    assert first["pnl_usd"] == pytest.approx(390.0)
    assert first["sell_signal"] == pd.Timestamp("2024-01-12") and first[
        "exit"
    ] == pd.Timestamp("2024-01-16")
    monkeypatch.setattr(m, "single_quote", lambda *args: (10.0, 0.0))
    old = simulate(m, Variant("Baseline"), [event("2024-01-05")])[0][0]
    assert old["exit"] == old["expiry"] and old["exit_session"] == "开盘"


def test_unclosed_tail_and_signal_level_profit_factor():
    m = example_market()
    rows, _ = simulate(
        m,
        Variant(
            "C",
            "weekly",
            45,
            1.0,
            5.0,
            stop="low",
            add="none",
            cooldown=5,
            target=10.0,
            runner=10.0,
            activation=10.0,
            drop=0.4,
        ),
        [event("2024-03-20")],
    )
    assert len(rows) == 2 and all(p["exit"] is None for p in rows)
    for p in rows:
        p["earnings_dates"] = []
    a = score(rows, m.v)
    assert a["settled"] == 0 and a["open_units"] == 2 and a["realized"] == 0
    assert a["net"] == pytest.approx(a["unrealized"])
    assert drawdown({2: -20.0, 1: 10.0, 3: 10.0}) == 20.0
    left = Variant("B", "weekly", 35, target=0.8)
    middle = replace(left, target=1.0)
    right = replace(left, target=1.5)
    assert neighbor_map([left, middle, right])[left.key] == [middle.key]
