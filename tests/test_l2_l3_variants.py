from dataclasses import replace
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from mrna_monitor import earnings, runtime
from mrna_monitor.config import load_config
from mrna_monitor.l3_rules import (
    RuleSwitches,
    confirmation_action,
    depth_required,
    eligibility,
    strong_pullback,
)
from mrna_monitor.paper import mark_positions
from mrna_monitor.rule_execution import candidate_decisions, single_calls
from mrna_monitor.rule_metrics import EntryMetrics, random_sets
from mrna_monitor.rule_paper import admission, decide_pending, fill_confirmed_open
from mrna_monitor.state import empty_state, process_close
from mrna_monitor.variant_calls import Market


def bars(n=66):
    cfg = load_config()
    ids = runtime._market_schedule(
        cfg, pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-06-30").date()
    ).index[:n]
    return pd.DataFrame(
        {
            "Open": 100.0,
            "High": 102.0,
            "Low": 98.0,
            "Close": 100.0,
            "sma10": 100.0,
            "sma20": 95.0,
            "sma50": 95.0,
            "sma200": 80.0,
            "atr14": 2.0,
            "rv20": 0.6,
            "below20_streak": 0,
            "swing_id": "A",
            "distance60": 0.2,
            "rsi14": 45.0,
            "return15": 0.0,
            "high52w": 110.0,
            "return60": 0.0,
            "Volume": 1000.0,
        },
        index=ids,
    )


def config(**changes):
    cfg = load_config()
    cfg["path_study"]["historical"] = True
    cfg["l2_l3_variants"] = RuleSwitches(**changes).overlay()
    return cfg


def t3(f):
    f.loc[f.index[1], ["Open", "High", "Low", "Close", "distance60"]] = [
        104,
        105,
        96,
        99,
        0.03,
    ]


def test_v1_retains_eligibility_after_l2_invalidation_then_clears_below_sma200():
    f = bars(7)
    t3(f)
    d = f.index
    f.loc[d[2], ["High", "Close"]] = [109, 108]
    f.loc[d[3], "below20_streak"] = 2
    f.loc[d[4], ["Close", "Low"]] = [79, 78]
    f.loc[d[5], ["below20_streak", "swing_id"]] = [2, "B"]
    cfg = config(eligibility_sessions=40, label_l2_strength=True)
    st = empty_state()
    assert process_close(f, 1, st, cfg)[0]["strength"] == "弱" and st["l3_eligible"]
    before = dict(st["internal_fired_l2"])
    process_close(f, 2, st, cfg)
    assert (
        st["level2_events"][0]["status"] == "invalidated" and st["current_level"] == 0
    )
    assert st["l3_eligible"] and not st["armed"] and st["internal_fired_l2"] == before
    assert process_close(f, 3, st, cfg)[0]["type"] == "level3"
    process_close(f, 4, st, cfg)
    assert not st["l3_eligible"] and "l3_eligible_since" not in st
    assert not process_close(f, 5, st, cfg)


@pytest.mark.parametrize("n", [40, 60])
def test_v1_trading_session_boundary_renewal_and_sma_equality(n):
    f = bars(n + 4)
    st = {}
    assert eligibility(f, 0, st, True, n) and eligibility(f, n - 1, st, False, n)
    assert not eligibility(f, n, st, False, n)
    f.loc[f.index[n], "Close"] = 80.0
    assert eligibility(f, n, st, True, n)
    assert eligibility(f, n + 1, st, True, n) and st["l3_eligible_since"] == str(
        f.index[n + 1].date()
    )
    f.loc[f.index[n + 2], "Close"] = 79.0
    assert not eligibility(f, n + 2, st, True, n)


def test_v2_current_first_hit_is_consumed_only_after_all_three_gates():
    f = bars(7)
    cfg = config()
    st = empty_state()
    f["below20_streak"] = 2
    assert not process_close(f, 0, st, cfg)
    st["current_level"] = 2
    f.loc[f.index[1], "distance60"] = 0.14
    assert not process_close(f, 1, st, cfg)
    f.loc[f.index[2], "sma200"] = 100.0
    assert not process_close(f, 2, st, cfg) and "C1" not in st["fired_signals"]
    assert process_close(f, 3, st, cfg)[0]["signals"] == ["C1"]
    assert not process_close(f, 4, st, cfg)
    f.loc[f.index[5], "swing_id"] = "B"
    assert process_close(f, 5, st, cfg)[0]["signals"] == ["C1"]


@pytest.mark.parametrize(
    "floor,k", [(0.08, 2.5), (0.08, 3.0), (0.10, 2.5), (0.10, 3.0)]
)
def test_v3_strictly_below_rejects_equality_fires_once(floor, k):
    f = bars(4)
    cfg = config(adaptive_floor=floor, atr_multiple=k)
    opts = RuleSwitches(adaptive_floor=floor, atr_multiple=k)
    st = empty_state()
    st["current_level"] = 2
    f["atr14"] = 5.0
    f["below20_streak"] = 2
    limit = depth_required(f.iloc[0], 0.15, opts)
    assert limit == pytest.approx(max(floor, k * 0.05))
    f["distance60"] = limit
    f.loc[f.index[0], "distance60"] = limit - 1e-6
    assert not process_close(f, 0, st, cfg)
    assert process_close(f, 1, st, cfg)[0]["signals"] == ["C1"]
    assert not process_close(f, 2, st, cfg)
    f["atr14"] = 0.1
    assert depth_required(f.iloc[0], 0.15, opts) == floor


def test_v4_per_bar_touch_rising_sma_and_wave_dedup():
    f = bars(15)
    f["Close"] = 103.0
    f["High"] = 105.0
    f["Low"] = 99.0
    f["sma20"] = 96.0
    f.iloc[:3, f.columns.get_loc("sma20")] = 94.0
    f.loc[f.index[9], "Low"] = 97.0
    cfg = config(strong_pullback=True)
    st = empty_state()
    st["current_level"] = 2
    assert strong_pullback(f, 10) and process_close(f, 10, st, cfg)[0]["signals"] == [
        "C4"
    ]
    assert strong_pullback(f, 11) and not process_close(f, 11, st, cfg)
    assert not strong_pullback(f, 12)
    f.loc[f.index[10], "sma10"] = 103.0
    assert not strong_pullback(f, 10)
    f.loc[f.index[10], ["sma10", "sma20"]] = [100.0, 94.0]
    assert not strong_pullback(f, 10)


@pytest.mark.parametrize("mode,action", [("a", "expired"), ("b", "fallback")])
def test_v5_limit_prefix_and_fixed_invalidation_barrier(mode, action):
    f = bars(9)
    d = f.index
    e = [{"date": d[0], "cluster": d[0], "signals": ["C1"]}]
    assert confirmation_action(f, 0, 0, mode) == "pending"
    part, _ = candidate_decisions(f.iloc[:5], e, mode)
    assert part[d[0]]["timing_decision"] == "pending"
    assert confirmation_action(f, 5, 0, mode) == action
    f.loc[d[2], ["Open", "High", "Low", "Close", "sma10", "atr14"]] = [
        93,
        99,
        92,
        95,
        94,
        100,
    ]
    assert confirmation_action(f, 2, 0, mode) == "breach"
    # Equality with the signal low minus its ATR survives and can confirm.
    f.loc[d[2], "Close"] = 96.0
    assert confirmation_action(f, 2, 0, mode) == "confirmed"
    a, plan = candidate_decisions(f, e, mode)
    assert a[d[0]]["decision_date"] == d[2] and list(plan) == [d[2]]


def test_v5_same_strike_rule_original_expiry_and_actual_buy_plus_seven():
    f = bars(44)
    d = f.index
    cfg = config()
    f.loc[d[4], ["Open", "High", "Close"]] = [100, 104, 103]
    f.loc[d[5], ["Open", "High"]] = [104, 105]
    m = Market(f, cfg, 1.2)
    event = {"date": d[2], "cluster": d[2], "signals": ["C1"]}
    old, baseline = single_calls(m, [event], RuleSwitches())
    new, legs = single_calls(m, [event], RuleSwitches(confirmation_entry="a"))
    assert old[d[2]]["entry"] == d[3] and new[d[2]]["entry"] == d[5]
    assert legs[0]["expiry"] == baseline[0]["expiry"] and legs[0][
        "strike"
    ] == pytest.approx(104 * 1.03)
    assert legs[1]["entry"] == d[d.searchsorted(d[5] + pd.Timedelta(days=7))]


def test_v6_bypasses_one_cluster_lockout_and_keeps_prior_position():
    f = bars(44)
    d = f.index
    cfg = config()
    f.loc[d[5], ["Open", "Close", "Low"]] = [98, 97, 96]
    f.loc[d[6], ["Open", "Close", "Low"]] = [97, 96, 95]
    events = [{"date": d[i], "cluster": d[2], "signals": ["C1"]} for i in (2, 5, 6)]
    m = Market(f, cfg, 1.2)
    old, _ = single_calls(m, events, RuleSwitches())
    new, legs = single_calls(m, events, RuleSwitches(cluster_add=True))
    assert old[d[5]]["trade_status"] == "cooldown"
    assert (
        new[d[5]]["entry_reason"] == "同簇额外入场"
        and new[d[6]]["trade_status"] == "cluster_cap"
    )
    assert len(legs) == 4 and legs[0]["exit"] > new[d[5]]["entry"]
    group = [{"date": str(d[2].date()), "cluster": "a", "status": "open", "spot": 100}]
    source = {"date": str(d[5].date()), "close": 97.01, "atr": 2}
    assert admission(group, "a", source["date"], source, True) == "cluster_open"
    source["close"] = 97
    assert admission(group, "a", source["date"], source, True) == "additional"
    assert admission(group, "a", group[0]["date"], source, True) == "same_day_record"


@pytest.mark.parametrize("armed,expected", [(False, "弱"), (True, "强")])
def test_v7_strength_reaches_mail_subject_and_both_have_v1_eligibility(
    tmp_path, monkeypatch, armed, expected
):
    f = bars(3).iloc[:2].copy()
    t3(f)
    d = f.index[-1]
    cfg = config(eligibility_sessions=40, label_l2_strength=True)
    cfg["path_study"]["effective_from"] = "2020-01-01"
    cfg["state"]["path"] = str(tmp_path / "state.json")
    cfg["reports"]["directory"] = str(tmp_path)
    if armed:
        f.loc[d, ["return15", "rsi14"]] = [0.45, 83.0]
    monkeypatch.setattr(runtime, "_fetch_frame", lambda *args: f)
    monkeypatch.setattr(runtime, "add_indicators", lambda raw, config: raw)
    monkeypatch.setattr(
        runtime, "mark_weekly_final_sessions", lambda data, schedule: data
    )
    monkeypatch.setattr(earnings, "upcoming_text", lambda *a: "未知")
    sent = []

    class Sink:
        def send(self, title, body, **kwargs):
            sent.append(title)
            return True

    now = datetime.combine(
        d.date(), datetime.min.time(), tzinfo=ZoneInfo("America/New_York")
    )
    state = runtime._process_session(cfg, empty_state(), Sink(), "close", d.date(), now)
    assert any(f"止盈/减仓提醒（{expected} L2）" in title for title in sent)
    assert state["l3_eligible"] and state["level2_events"][0]["strength"] == expected


def test_v5_paper_open_uses_prev_iv_original_low_and_retries_only_once():
    f = bars(12)
    d = f.index
    opts = RuleSwitches(confirmation_entry="a")
    cfg = config(confirmation_entry="a")
    st = empty_state()
    src = 2
    assert not decide_pending(st, f.iloc[: src + 1], ["C1"], cfg, opts)
    f.loc[d[3], ["High", "Close"]] = [104, 103]
    choice = decide_pending(st, f.iloc[:4], [], cfg, opts)
    assert choice["date"] == str(d[2].date()) and not st["paper_l3"]
    f.loc[d[4], ["Open", "High", "Low", "Close", "rv20"]] = [108, 109, 95, 96, 8.0]
    fill_confirmed_open(st, f.iloc[:5], cfg, opts)
    fill_confirmed_open(st, f.iloc[:5], cfg, opts)
    (book,) = st["paper_l3"]
    assert book["spot"] == 108 and book["entry_iv"] == pytest.approx(0.6 * 1.2)
    (notice,) = mark_positions(st, f.iloc[:5])
    assert notice["signal_date"] == str(d[2].date()) and notice["signal_low"] == 98


def test_random_reference_next_open_distinct_and_maturity():
    f = bars(60)
    f["Close"] = np.arange(len(f)) + 100.0
    f["High"] = f.Close + 1
    f["sma200"] = 0.0
    m = EntryMetrics(f)
    p = random_sets(50, 8)
    assert p.shape == (10000, 8) and np.all(np.diff(np.sort(p, axis=1), axis=1) > 0)
    assert (p == random_sets(50, 8)).all() and not m.random_pool.iat[0]
    assert m.metrics.r5.iat[0] == pytest.approx(f.Close.iat[5] / f.Open.iat[0] - 1)
    assert pd.isna(m.metrics.r40.iat[-1])
    assert pd.isna(m.metrics.bias.iat[-1])


def test_new_switches_are_optional_and_reject_off_grid():
    from mrna_monitor.l3_rules import switches

    assert switches(load_config()) is None
    assert (
        switches({"l2_l3_variants": {"enabled": False, "eligibility_sessions": 17}})
        is None
    )
    with pytest.raises(ValueError):
        replace(RuleSwitches(), eligibility_sessions=17)


def test_v6_requires_discount_even_after_the_original_wait_ends():
    f = bars(50)
    d = f.index
    market = Market(f, config(), 1.2)
    events = [{"date": d[i], "cluster": d[2], "signals": ["C1"]} for i in (2, 8, 14)]
    base, _ = single_calls(market, events, RuleSwitches())
    variant, legs = single_calls(market, events, RuleSwitches(cluster_add=True))
    assert base[d[14]]["trade_status"] == "filled"
    assert any(p["entry"] <= d[14] < p["exit"] for p in legs)
    assert variant[d[14]]["trade_status"] == "cluster_open"


def test_v5_wait_cannot_requalify_a_source_inside_incumbent_cooldown():
    f = bars(50)
    d = f.index
    f.loc[d[3], ["Close", "High"]] = [104, 105]
    market = Market(f, config(), 1.2)
    first = {"date": d[2], "cluster": d[2], "signals": ["C1"]}
    opts = RuleSwitches(confirmation_entry="b")
    _, legs = single_calls(market, [first], opts)
    addon = next(p for p in legs if p["leg"] == "补仓")
    eligible_i = (
        d.get_loc(addon["entry"]) + market.timing["ignore_sessions_after_add"] + 1
    )
    source = d[eligible_i - 1]
    events = [first, {"date": source, "cluster": source, "signals": ["C2"]}]
    choices, _ = single_calls(market, events, opts)
    assert choices[source]["decision_date"] > d[eligible_i]
    assert choices[source]["trade_status"] == "cooldown"
