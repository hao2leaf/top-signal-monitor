import pandas as pd

from mrna_monitor.indicators import add_indicators


def test_swing_high_is_available_only_after_right_hand_confirmation():
    dates = pd.bdate_range("2024-01-01", periods=40)
    close = [100 + (i % 7) for i in range(40)]
    high = [value + 1 for value in close]
    high[20] = 150
    low = [value - 1 for value in close]
    frame = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "Volume": 1000}, index=dates)
    config = {"indicators": {"sma_days": [10, 20, 50], "rsi_period": 14, "atr_period": 14,
                             "atr_mean_days": 20, "volume_mean_days": 20, "high_days": [20, 60],
                             "return_days": 15, "swing_left": 5, "swing_right": 5, "weekly_sma_period": 10}}
    result = add_indicators(frame, config)
    assert pd.isna(result["confirmed_swing_high"].iloc[24])
    assert result["confirmed_swing_high"].iloc[25] == 150

