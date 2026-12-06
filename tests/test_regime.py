import pandas as pd
import pytest

from mrna_monitor.indicators import add_indicators
from mrna_monitor.signals import regime_filter_status
from mrna_monitor.state import empty_state, process_close


REGIME_CONFIG = {
    "regime_filter": {
        "enabled": True,
        "min_sma50_premium": 0.30,
        "return_lookback_sessions": 60,
        "min_return": 0.80,
        "high_lookback_sessions": 252,
        "max_distance_from_52w_high": 0.15,
    },
    "thresholds": {
        "overheat": {
            "sma50_premium": 0.35, "daily_rsi": 78, "weekly_rsi": 80,
            "return_15d": 0.40, "consecutive_green_weeks": 5,
            "atr_multiple": 1.5, "required_count": 2,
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
        "invalidation": {"trading_sessions": 10},
    },
}


def test_regime_passes_when_sma50_premium_meets_threshold_and_price_is_near_52w_high():
    row = pd.Series({"Close": 130.0, "sma50": 100.0, "return60": 0.20, "high52w": 150.0})

    passes, metrics = regime_filter_status(row, REGIME_CONFIG)

    assert passes is True
    assert metrics["growth_ok"] is True
    assert metrics["near_52w_high"] is True


def test_regime_also_passes_on_60_session_return_alternative():
    row = pd.Series({"Close": 120.0, "sma50": 110.0, "return60": 0.80, "high52w": 140.0})

    passes, metrics = regime_filter_status(row, REGIME_CONFIG)

    assert passes is True
    assert metrics["sma50_premium"] < 0.30


def test_regime_requires_growth_condition_and_nearness_to_52w_high():
    no_growth = pd.Series({"Close": 120.0, "sma50": 110.0, "return60": 0.79, "high52w": 140.0})
    too_far_from_high = pd.Series({"Close": 120.0, "sma50": 100.0, "return60": 0.80, "high52w": 150.0})

    assert regime_filter_status(no_growth, REGIME_CONFIG)[0] is False
    assert regime_filter_status(too_far_from_high, REGIME_CONFIG)[0] is False


def test_regime_indicators_use_60_sessions_and_252_session_high():
    dates = pd.bdate_range("2023-01-02", periods=270)
    close = pd.Series(range(100, 370), index=dates, dtype=float)
    frame = pd.DataFrame({
        "Open": close - 0.5,
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": 1000.0,
    })
    config = {
        "indicators": {
            "sma_days": [10, 20, 50], "rsi_period": 14, "atr_period": 14,
            "atr_mean_days": 60, "volume_mean_days": 20, "high_days": [20, 60],
            "return_days": 15, "swing_left": 5, "swing_right": 5,
            "weekly_sma_period": 10,
        },
        "regime_filter": {"return_lookback_sessions": 60, "high_lookback_sessions": 252},
    }

    result = add_indicators(frame, config)

    assert result["return60"].iloc[60] == pytest.approx(close.iloc[60] / close.iloc[0] - 1.0)
    assert result["high52w"].iloc[251] == pytest.approx(frame["High"].iloc[:252].max())


def test_regime_failure_logs_overheat_hits_without_arming_or_emitting_alerts():
    dates = pd.bdate_range("2024-01-02", periods=3)
    rows = []
    for _ in dates:
        rows.append({
            "Open": 100.0, "High": 131.0, "Low": 99.0, "Close": 100.5, "Volume": 1000,
            "sma10": 100.0, "sma20": 100.0, "sma50": 100.0,
            "rsi14": 60.0, "rsi14_week": 60.0, "return15": 0.0,
            "green_week_streak": 0, "atr14": 2.0, "atr14_mean60": 2.0,
            "high20": 131.0, "high20_prev": 131.0, "high60": 135.0,
            "distance60": 0.04, "close_position": 0.75, "day_return": 0.0,
            "bearish_engulfing": False, "latest_swing_high_rsi": 60.0,
            "below20_streak": 0, "c2_break_level": float("nan"),
            "is_week_final": False, "week_close": 100.0, "sma10w": 100.0,
            "return60": 0.0, "high52w": 175.0, "swing_id": "swing-a",
        })
    rows[2].update({"Close": 136.0, "High": 137.0, "rsi14": 80.0})
    frame = pd.DataFrame(rows, index=dates)
    state = empty_state()

    alerts = process_close(frame, 2, state, REGIME_CONFIG)

    assert alerts == []
    assert state["armed"] is False
    assert state["current_level"] == 0
    suppressed = [x["signal"] for x in state["signal_log"] if x["status"] == "suppressed_by_regime"]
    assert suppressed == ["O1", "O2"]


def test_regime_failure_logs_reversal_and_confirmation_hits_without_level3_alert():
    dates = pd.bdate_range("2024-01-02", periods=3)
    rows = []
    for _ in dates:
        rows.append({
            "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1000,
            "sma10": 100.0, "sma20": 100.0, "sma50": 100.0,
            "rsi14": 60.0, "rsi14_week": 60.0, "return15": 0.0,
            "green_week_streak": 0, "atr14": 2.0, "atr14_mean60": 2.0,
            "high20": 101.0, "high20_prev": 101.0, "high60": 110.0,
            "distance60": 0.05, "close_position": 0.75, "day_return": 0.0,
            "volume_ratio": 1.0, "bearish_engulfing": False,
            "latest_swing_high_rsi": 60.0, "below20_streak": 0,
            "c2_break_level": float("nan"), "is_week_final": False,
            "week_close": 100.0, "sma10w": 100.0,
            "return60": 0.0, "high52w": 200.0, "swing_id": "swing-b",
        })
    rows[1].update({"Low": 99.0, "Close": 100.0})
    rows[2].update({
        "Open": 101.0, "High": 102.0, "Low": 98.0, "Close": 99.0,
        "high20": 102.0, "high20_prev": 101.0,
        "close_position": 0.25, "volume_ratio": 1.5,
        "below20_streak": 2, "day_return": -0.01,
    })
    frame = pd.DataFrame(rows, index=dates)
    state = empty_state()
    state.update({"armed": True, "armed_since": dates[0].date().isoformat(), "current_level": 2})

    alerts = process_close(frame, 2, state, REGIME_CONFIG)

    assert alerts == []
    assert state["current_level"] == 2
    suppressed = {x["signal"] for x in state["signal_log"] if x["status"] == "suppressed_by_regime"}
    assert {"T1", "T8", "C1"}.issubset(suppressed)

