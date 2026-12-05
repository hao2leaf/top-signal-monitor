from datetime import timedelta

import pandas as pd
import pytest

from mrna_monitor.signals import confirmation_signals, overheat_signals, reversal_signals


THRESHOLDS = {
    "overheat": {
        "sma50_premium": 0.35, "daily_rsi": 78, "weekly_rsi": 80,
        "return_15d": 0.40, "consecutive_green_weeks": 5, "atr_multiple": 1.5,
        "required_count": 2,
    },
    "reversal": {
        "high60_distance_gate": 0.05, "t1_close_position_max": 0.33,
        "t1_volume_multiple": 1.5, "t3_gap_up": 0.03,
        "t4_high60_distance_max": 0.10, "t4_daily_drop": 0.07,
        "t4_volume_multiple": 2.0, "t5_gap_down": 0.02,
        "t6_rsi_divergence": 5, "key_level": 281,
        "t7_close_below_key_level": 0.02,
    },
    "confirmation": {"sma20_below_sessions": 2, "drawdown_for_instruction": 0.20},
}


def base_row():
    return {
        "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000.0,
        "sma10": 100.0, "sma20": 100.0, "sma50": 100.0,
        "rsi14": 60.0, "rsi14_week": 60.0, "return15": 0.0,
        "green_week_streak": 0, "atr14": 2.0, "atr14_mean60": 2.0,
        "volume20": 1000.0, "volume_ratio": 1.0,
        "high20": 102.0, "high20_prev": 102.0, "high60": 110.0,
        "distance60": 0.086, "close_position": 0.75, "day_return": 0.0,
        "bearish_engulfing": False, "latest_swing_high_rsi": 60.0,
        "below20_streak": 0, "c2_break_level": float("nan"),
        "is_week_final": False, "week_close": 100.0, "sma10w": 100.0,
    }


def frame_with(overrides=None, previous=None):
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    rows = [base_row(), base_row(), base_row()]
    rows[2].update(overrides or {})
    if previous:
        rows[1].update(previous)
    return pd.DataFrame(rows, index=dates)


@pytest.mark.parametrize(
    "name,changes",
    [
        ("O1", {"Close": 136.0}),
        ("O2", {"rsi14": 78.0}),
        ("O3", {"return15": 0.40}),
        ("O4", {"green_week_streak": 5}),
        ("O5", {"atr14": 3.0}),
    ],
)
def test_each_overheat_signal_has_constructed_case(name, changes):
    row = pd.Series({**base_row(), **changes})
    assert name in overheat_signals(row, THRESHOLDS)


@pytest.mark.parametrize(
    "name,changes,previous",
    [
        ("T1", {"High": 102.0, "Low": 98.0, "Close": 99.0, "high20": 102.0, "volume_ratio": 1.5, "close_position": 0.25}, None),
        ("T2", {"High": 103.0, "high20": 103.0, "high20_prev": 102.0, "Close": 98.0}, {"Low": 99.0}),
        ("T3", {"Open": 104.0, "Close": 99.0}, {"Close": 100.0}),
        ("T4", {"Close": 100.0, "distance60": 0.09, "day_return": -0.08, "volume_ratio": 2.0}, {"Close": 108.7}),
        ("T5", {"Open": 97.0, "Close": 96.0}, {"Low": 99.0}),
        ("T6", {"High": 103.0, "high20": 103.0, "high20_prev": 102.0, "rsi14": 50.0, "latest_swing_high_rsi": 55.0}, None),
        ("T7", {"High": 282.0, "Close": 275.0}, None),
        ("T8", {"Close": 99.0}, None),
    ],
)
def test_each_reversal_signal_has_constructed_case(name, changes, previous):
    frame = frame_with(changes, previous)
    armed_since = frame.index[0].date().isoformat() if name != "T8" else frame.index[1].date().isoformat()
    assert name in reversal_signals(frame, 2, True, armed_since, THRESHOLDS)


@pytest.mark.parametrize(
    "name,changes",
    [
        ("C1", {"below20_streak": 2}),
        ("C2", {"c2_break_level": 90.0, "Close": 89.0}),
        ("C3", {"is_week_final": True, "week_close": 90.0, "sma10w": 100.0}),
    ],
)
def test_each_confirmation_signal_has_constructed_case(name, changes):
    row = pd.Series({**base_row(), **changes})
    assert name in confirmation_signals(row, THRESHOLDS)

