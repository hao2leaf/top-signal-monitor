from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mrna_monitor.config import load_config
from mrna_monitor.indicators import add_indicators
from mrna_monitor.l2_combined import (
    VALIDATION_PEAKS,
    differences,
    gate,
    migrate_internal,
)
from mrna_monitor.l2_diagnostic import baseline_config
from mrna_monitor.signals import evaluate_conditions, reversal_signals
from mrna_monitor.state import empty_state, process_close

CFG = load_config(str(Path(__file__).resolve().parents[1] / "config.yaml"))


def neutral(n):
    return pd.DataFrame(
        {
            "Close": 100.0,
            "Open": 100.0,
            "High": 101.0,
            "Low": 98.0,
            "sma10": 90.0,
            "sma50": 100.0,
            "sma200": 80.0,
            "distance60": 0.2,
            "return15": 0.0,
            "rsi14": 50.0,
            "high20": 120.0,
            "high20_prev": 120.0,
            "swing_id": "w",
            "below20_streak": 0,
        },
        index=pd.bdate_range("2026-08-03", periods=n),
    )


def test_arm_uses_twentieth_quiet_session_and_refreshes_on_hot_boundary():
    f = neutral(42)
    d = f.index
    f.loc[[d[0], d[20]], ["return15", "rsi14"]] = [0.41, 79.0]
    f.loc[d[40], "sma10"] = 110
    state = empty_state()
    for i in range(40):
        process_close(f, i, state, CFG)
        assert state["armed"] and state["armed_since"] == str(d[0].date())
    assert state["armed_last_hot"] == str(d[20].date())
    assert "T8" not in evaluate_conditions(f, 40, state, CFG)["reversal"]
    process_close(f, 40, state, CFG)
    assert not state["armed"] and state["armed_since"] is None
    assert state["current_level"] == 1 and not state.get("armed_last_hot")


def test_below_sma50_wins_over_hot_and_retains_internal_l3_parent():
    f = neutral(2)
    f.loc[f.index[-1], ["Close", "rsi14", "return15", "sma10", "below20_streak"]] = [
        99,
        79,
        0.41,
        110,
        2,
    ]
    state = empty_state()
    state.update(armed=True, current_level=2, armed_since=str(f.index[0].date()))
    events = process_close(f, 1, state, CFG)
    assert not state["armed"]
    assert [(e["type"], e["signals"]) for e in events] == [("level3", ["C1"])]
    assert process_close(f, 1, state, CFG) == []


@pytest.mark.parametrize(
    "age,hi,ref,close,t6,t7",
    [
        (60, 101, 100, 97.9, True, True),
        (61, 101, 100, 97.9, False, True),
        (60, 100, 100, 97.9, False, False),
        (60, 101, 100, 98, True, False),
        (10, 101, np.nan, 97, False, False),
    ],
)
def test_combined_reversal_boundaries(age, hi, ref, close, t6, t7):
    f = neutral(2)
    f.loc[
        f.index[-1],
        [
            "ref_age",
            "High",
            "ref_price",
            "Close",
            "high20_prev",
            "latest_swing_high_rsi",
        ],
    ] = [age, hi, ref, close, 99, 55]
    codes = reversal_signals(f, 1, True, str(f.index[0].date()), CFG["thresholds"])
    assert ("T6" in codes, "T7" in codes) == (t6, t7)


def test_indicator_reference_first_visible_after_confirmation_close():
    f = neutral(36)[["Open", "High", "Low", "Close"]].assign(Volume=1000)
    f.loc[f.index[15], "High"] = 125.0
    x = add_indicators(f, CFG)
    assert pd.isna(x.ref_price.iloc[20])
    assert x.confirmed_swing_high.iloc[20] == x.ref_price.iloc[21] == 125
    assert x.ref_age.iloc[21] == 6
    pd.testing.assert_frame_equal(x.iloc[:21], add_indicators(f.iloc[:21], CFG))
    assert "key_level" not in CFG["thresholds"]["reversal"]
    assert "key_level" in baseline_config(CFG)["thresholds"]["reversal"]


def test_gate_checks_peak_id_date_codes_and_count_separately():
    m = {
        "训练": {"peaks": {"2021-08-10": ("2021-08-02", -6)}},
        "验证": {"days": 26, "peaks": {d: (d, 0) for d in VALIDATION_PEAKS}},
    }
    newer = deepcopy(m)
    old = {"2026-03-30": ["C1", "C3"]}
    assert all(gate(m, newer, old, old))
    assert gate(m, newer, old, {"2026-03-31": ["C1", "C3"]}) == (True, True, False)
    assert gate(m, newer, old, {"2026-03-30": ["C3"]}) == (True, True, False)
    newer["验证"]["days"] += 1
    newer["训练"]["peaks"]["2021-08-10"] = None
    assert gate(m, newer, old, old) == (False, False, True)
    newer = deepcopy(m)
    newer["验证"]["peaks"][next(iter(VALIDATION_PEAKS))] = None
    assert not gate(m, newer, old, old)[0]


def test_migration_copies_internal_checks_without_inventing_deliveries():
    live = empty_state()
    day = "2026-12-09"
    live.update(
        last_processed_date=day,
        paper_l3=[{"date": "2026-11-23", "status": "open"}],
        published_l2=[{"date": "2026-12-04", "status": "active"}],
        delivered=["mail"],
        signal_log=[{"status": "delivered"}],
        close_results={day: {"level": 2}},
    )
    rebuilt = empty_state()
    rebuilt.update(
        last_processed_date=day,
        current_level=2,
        armed=True,
        armed_since=day,
        armed_last_hot=day,
        fired_signals={"C1": {"date": day}},
        internal_fired_l2={"T7": {"date": day}},
        level2_events=[{"date": day, "status": "active", "internal_only": True}],
        paper_l3=[{"date": "2020-03-13"}],
        published_l2=[{"date": day}],
        delivered=["historical"],
    )
    previous = deepcopy(live)
    out = migrate_internal(live, rebuilt, "2020-01-02")
    assert out["current_level"] == 2 and out["armed_last_hot"] == day
    for key in ("fired_signals", "internal_fired_l2", "level2_events"):
        assert out[key] == rebuilt[key]
    for key in ("paper_l3", "published_l2", "delivered", "signal_log", "close_results"):
        assert out[key] == previous[key]
    assert live == previous and migrate_internal(out, rebuilt, "2020-01-02") == out
    for change in (
        {"last_processed_date": "2026-12-10"},
        {"provisional": [{"date": "2026-12-10"}]},
    ):
        with pytest.raises(ValueError):
            migrate_internal(dict(live, **change), rebuilt, "2020-01-02")


def test_diff_separates_new_dates_from_changes_to_existing_codes():
    before = {"L2": {"2024-01-02": ["T2"], "2024-01-03": ["T6"]}}
    after = {"L2": {"2024-01-03": ["T6", "T7"], "2024-01-04": ["T8"]}}
    diff = differences(before, after)
    assert list(diff["变化"]) == ["删除", "代码变化", "新增"]
