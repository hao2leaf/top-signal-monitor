import pandas as pd

from mrna_monitor.state import empty_state, process_close


CONFIG = {
    "thresholds": {
        "overheat": {"sma50_premium": 0.35, "daily_rsi": 78, "weekly_rsi": 80,
                      "return_15d": 0.40, "consecutive_green_weeks": 5, "atr_multiple": 1.5,
                      "required_count": 2},
        "reversal": {"high60_distance_gate": 0.05, "t1_close_position_max": 0.33,
                     "t1_volume_multiple": 1.5, "t3_gap_up": 0.03,
                     "t4_high60_distance_max": 0.10, "t4_daily_drop": 0.07,
                     "t4_volume_multiple": 2.0, "t5_gap_down": 0.02,
                     "t6_rsi_divergence": 5, "key_level": 281,
                     "t7_close_below_key_level": 0.02},
        "confirmation": {"sma20_below_sessions": 2, "drawdown_for_instruction": 0.20},
        "invalidation": {"trading_sessions": 10},
    }
}


def test_level2_deduplicates_in_a_swing_and_invalidates_on_close_above_signal_high():
    dates = pd.bdate_range("2024-01-02", periods=4)
    rows = []
    for i in range(4):
        rows.append({
            "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1000,
            "sma10": 99.0, "sma20": 98.0, "sma50": 100.0,
            "rsi14": 50.0, "rsi14_week": 50.0, "return15": 0.0,
            "green_week_streak": 0, "atr14": 2.0, "atr14_mean60": 2.0,
            "volume20": 1000.0, "volume_ratio": 1.0,
            "high20": 101.0, "high20_prev": 103.0, "high60": 110.0,
            "distance60": 0.05, "close_position": 0.5, "day_return": 0.0,
            "bearish_engulfing": False, "latest_swing_high_rsi": 60.0,
            "below20_streak": 0, "c2_break_level": float("nan"),
            "is_week_final": False, "week_close": 100.0, "sma10w": 100.0,
            "swing_id": "swing-a",
        })
    for i in (1, 2):
        rows[i].update({"High": 102.0, "Low": 98.0, "Close": 99.0,
                        "high20": 102.0, "volume_ratio": 1.5, "close_position": 0.25})
    rows[3].update({"High": 104.0, "Close": 103.0, "high20": 104.0, "day_return": 0.04})
    frame = pd.DataFrame(rows, index=dates)
    state = empty_state()
    state.update({"armed": True, "armed_since": dates[0].date().isoformat(), "current_level": 1})

    first = process_close(frame, 1, state, CONFIG)
    second = process_close(frame, 2, state, CONFIG)
    third = process_close(frame, 3, state, CONFIG)

    assert [event["type"] for event in first] == ["level2"]
    assert second == []
    assert len(state["level2_events"]) == 1
    assert [event["type"] for event in third] == ["invalidation"]
    assert state["level2_events"][0]["status"] == "invalidated"
    assert state["current_level"] == 0
    assert state["armed"] is False
