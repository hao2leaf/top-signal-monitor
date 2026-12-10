from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mrna_monitor.config import load_config
from mrna_monitor.l2_diagnostic import (
    add_pivot_reference,
    arm_session,
    baseline_config,
    new_codes,
    raw_reversals,
    replay_l2,
    verify_production,
)
from mrna_monitor.l2_diagnostic_stats import (
    cluster_marks,
    outcomes,
    peak_catalog,
    peak_matches,
    random_reference,
    wilson,
)
from mrna_monitor.state import empty_state, process_close

CFG = baseline_config(load_config(str(Path(__file__).resolve().parents[1] / "config.yaml")))


def bars(n=28):
    index = pd.bdate_range("2024-02-01", periods=n)
    values = {
        "High": 101.0,
        "Low": 98.0,
        "Open": 99.0,
        "Close": 100.0,
        "sma50": 100.0,
        "sma10": 99.0,
        "distance60": 0.03,
        "day_return": 0.0,
        "volume_ratio": 1.0,
        "high20": 102.0,
        "high20_prev": 102.0,
        "rsi14": 55.0,
        "latest_swing_high_rsi": 60.0,
        "ref_age": 60.0,
        "ref_price": 102.0,
        "atr14": 2.0,
        "atr14_mean60": 2.0,
        "swing_id": "wave",
        "trend": "上方",
        "high52w": 200.0,
        "latest_swing_high_date": None,
        "bearish_engulfing": False,
    }
    return pd.DataFrame(values, index=index)


def test_armed_and_internal_level_persist_after_single_event_expires():
    frame = bars(24)
    frame.iloc[1, frame.columns.get_loc("bearish_engulfing")] = True
    state = empty_state()
    state.update(armed=True, armed_since=str(frame.index[0].date()), current_level=1)
    for i in range(1, len(frame)):
        process_close(frame, i, state, CFG)
    assert state["armed"] and state["current_level"] == 2
    assert state["level2_events"][0]["status"] == "expired"
    assert state["armed_since"] == str(frame.index[0].date())


def test_a_refresh_timeout_and_same_bar_sma50_veto():
    state = empty_state()
    last = arm_session("a", state, 0, "d0", None, True, False)
    assert last == 0
    assert (
        arm_session("a", state, 19, "d19", last, False, False) == 0 and state["armed"]
    )
    last = arm_session("a", state, 20, "d20", last, True, False)
    assert last == 20 and state["armed_since"] == "d0"
    assert (
        arm_session("a", state, 40, "d40", last, False, False) is None
        and not state["armed"]
    )
    assert (
        arm_session("a", state, 41, "d41", None, True, True) is None
        and not state["armed"]
    )
    arm_session("a", state, 42, "d42", None, True, False)
    assert state["armed_since"] == "d42"
    arm_session("a", state, 43, "d43", 42, False, True)
    assert not state["armed"]


def test_b_removes_only_near_high_entry_and_c_waits_for_fresh_companion():
    frame = bars(3)
    frame.loc[frame.index[-1], "bearish_engulfing"] = True
    state = empty_state()
    assert raw_reversals(frame, 2, state, CFG, "base") == ["T2"]
    assert raw_reversals(frame, 2, state, CFG, "b") == []
    state.update(armed=True, armed_since=str(frame.index[0].date()))
    assert raw_reversals(frame, 2, state, CFG, "b") == ["T2"]
    assert new_codes(state, ["T8"], "w", "d0", "internal_fired_l2", "c") == []
    assert new_codes(state, ["T2", "T8"], "w", "d1", "internal_fired_l2", "c") == [
        "T2",
        "T8",
    ]
    assert new_codes(state, ["T2"], "next", "d2", "internal_fired_l2", "c") == ["T2"]
    assert new_codes(state, ["T2", "T8"], "next", "d3", "internal_fired_l2", "c") == []


@pytest.mark.parametrize(
    "ref,age,accept",
    [
        (102.0, 60, True),
        (103.0, 60, False),
        (104.0, 10, False),
        (102.0, 61, False),
        (np.nan, 15, False),
    ],
)
def test_d_requires_breakout_and_pivot_occurrence_no_more_than_60_sessions_ago(
    ref, age, accept
):
    frame = bars(3)
    frame.loc[frame.index[-1], ["High", "ref_price", "ref_age"]] = [103.0, ref, age]
    assert "T6" in raw_reversals(frame, 2, empty_state(), CFG, "base")
    assert ("T6" in raw_reversals(frame, 2, empty_state(), CFG, "d")) == accept


@pytest.mark.parametrize(
    "hi,close,ref,expected",
    [
        (101.0, 97.9, 100.0, True),
        (100.0, 97.9, 100.0, False),
        (101.0, 98.0, 100.0, False),
        (101.0, 97.0, np.nan, False),
    ],
)
def test_e_dynamic_level_two_strict_tests_and_no_age_cap(hi, close, ref, expected):
    frame = bars(3)
    frame.loc[frame.index[-1], ["High", "Close", "ref_price", "ref_age"]] = [
        hi,
        close,
        ref,
        80.0,
    ]
    assert ("T7" in raw_reversals(frame, 2, empty_state(), CFG, "e")) == expected
    assert "T7" not in raw_reversals(frame, 2, empty_state(), CFG, "base")


def test_pivot_becomes_available_on_day_after_confirmation():
    f = bars(10)
    d = f.index
    f["confirmed_swing_high"] = np.nan
    f.loc[d[7], "confirmed_swing_high"] = 105.0
    f.loc[d[8] :, "latest_swing_high_date"] = str(d[2].date())
    x = add_pivot_reference(f)
    assert x.loc[: d[7], "ref_price"].isna().all()
    assert x.at[d[8], "ref_price"] == 105 and x.at[d[8], "ref_age"] == 6
    pd.testing.assert_frame_equal(x.loc[: d[7]], add_pivot_reference(f.loc[: d[7]]))


def test_f_uses_separate_internal_and_public_dedup_ledgers():
    f = bars(3)
    f.loc[f.index[1] :, "bearish_engulfing"] = True
    f.loc[f.index[2], ["sma50", "high52w"]] = [75.0, 110.0]
    raw = replay_l2(f, CFG)
    gated = replay_l2(f, CFG, "f")
    assert [r["date"] for r in raw] == [f.index[1]]
    assert [r["date"] for r in gated] == [f.index[2]]
    verify_production(f, CFG, gated, filtered=True)


def test_only_armed_can_emit_t4_on_an_actual_seven_percent_drop():
    frame = bars(3)
    frame.loc[
        frame.index[2],
        ["High", "Close", "high60", "distance60", "day_return", "volume_ratio"],
    ] = [100.0, 92.5, 100.0, 0.075, -0.075, 2.1]
    state = empty_state()
    assert "T4" not in raw_reversals(frame, 2, state, CFG, "base")
    state.update(armed=True, armed_since=str(frame.index[0].date()))
    assert "T4" in raw_reversals(frame, 2, state, CFG, "base")


def test_fixed_horizon_uses_strict_invalidation_and_excludes_own_bar_and_day_11():
    f = bars()
    s = f.index
    f.loc[s[0], ["High", "high20_prev", "Low"]] = [102.0, 101.0, 1.0]
    f.loc[s[10], ["High", "Close"]] = [102.0, 102.0]
    f.loc[s[11], ["High", "Close"]] = [200.0, 125.0]
    x = outcomes(f, {"训练": (s[0], s[-1])}).iloc[0]
    assert x.valid_high == 1 and x.valid_prior20 == 0
    assert x.fall10 == 1 and x.rise10 == 1 and x.rise20 == 50
    assert x.down10 == 0


def test_training_tail_never_uses_next_period_highs_or_losses():
    f = bars(24)
    x = outcomes(
        f, {"训练": (f.index[0], f.index[12]), "验证": (f.index[13], f.index[-1])}
    )
    assert pd.notna(x.loc[f.index[2], "valid_high"])
    assert pd.isna(x.loc[f.index[3], "valid_high"])
    assert x.loc[: f.index[12], "down20"].isna().all()
    assert pd.isna(x.loc[f.index[-1], "fall10"])


def test_path_excursions_require_price_order_across_candles():
    f = bars(21)
    f[["High", "Low", "Close"]] = 100.0
    f.loc[f.index[1], ["High", "Low"]] = [120.0, 80.0]
    f.loc[f.index[2], ["High", "Low"]] = [110.0, 89.0]
    x = outcomes(f, {"训练": (f.index[0], f.index[-1])}).iloc[0]
    assert (x.fall10, x.rise10) == (10.0, 10.0)
    assert (x.drawdown10, x.runup10) == (15.5, 15.0)


def test_clusters_chain_at_ten_sessions_and_keep_cross_year_anchor():
    d = pd.bdate_range("2023-12-20", periods=40)
    events = pd.DataFrame({"scenario": "base", "date": d[[0, 10, 20, 31]]})
    tagged = cluster_marks(events, d, 10)
    assert tagged["head"].tolist() == [True, False, False, True]
    assert tagged.cluster.tolist() == [d[0], d[0], d[0], d[31]]


def test_matched_baseline_uses_same_year_trend_weights_and_same_set_for_both_labels():
    pool = pd.DataFrame(
        {
            "year": [2020, 2020, 2021, 2021, 2022],
            "trend": ["上方", "下方", "上方", "上方", "上方"],
            "valid_high": [1, 0, 1, 1, 0],
            "valid_prior20": [0, 1, 0, 0, 1],
        }
    )
    target = pool.iloc[[0, 2]]
    result, strata = random_reference(pool, target, 40, 37)
    assert [r["reference"] for r in result] == [1.0, 0.0]
    assert [r["first_n"] for r in result] == [2, 2]
    assert [r["percentile"] for r in result] == [0.5, 0.5]
    assert {r["year"] for r in strata} == {2020, 2021}
    assert result == random_reference(pool, target, 40, 37)[0]


def test_wilson_and_empty_samples():
    assert wilson(9, 26) == pytest.approx((0.194122, 0.537794), abs=1e-6)
    assert wilson(0, 2)[0] == 0 and wilson(2, 2)[1] == 1
    assert all(np.isnan(wilson(0, 0)))


def test_peak_matching_is_signed_and_unmatched_peaks_remain_missing():
    idx = pd.bdate_range("2021-01-01", periods=200)
    f = pd.DataFrame({"High": 10.0}, index=idx)
    f.iloc[90, 0] = 100
    f.iloc[160, 0] = 150
    periods = {"训练": (idx[0], idx[149])}
    peaks = peak_catalog(f, periods)
    # The 60th future bar for day 90 lies beyond this training cutoff.
    assert not (peaks.get("peak", pd.Series(dtype=object)) == idx[90]).any()
    anchor = pd.DataFrame(
        [{"split": "训练", "peak": idx[90], "high": 100.0, "tag": "测试", "main": True}]
    )
    fired = pd.DataFrame(
        {"scenario": "base", "split": "训练", "date": idx[[78, 86, 93, 102]]}
    )
    result = peak_matches(f, fired, anchor).set_index("scenario")
    assert result.at["base", "delay"] == -4 and result.at["base", "post_delay"] == 3
    assert pd.isna(result.at["a", "delay"])
