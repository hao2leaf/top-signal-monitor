
import numpy as np
import pandas as pd


def rsi(values: pd.Series, period: int = 14) -> pd.Series:
    change = values.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    relative_strength = avg_gain / avg_loss.replace(0, np.nan)
    result = 100.0 - 100.0 / (1.0 + relative_strength)
    result = result.where(avg_loss.ne(0), 100.0)
    result = result.where(~(avg_loss.eq(0) & avg_gain.eq(0)), 50.0)
    return result


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous_close = frame["Close"].shift(1)
    true_range = pd.concat(
        [
            frame["High"] - frame["Low"],
            (frame["High"] - previous_close).abs(),
            (frame["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def _week_key(index: pd.DatetimeIndex) -> pd.PeriodIndex:
    return index.to_period("W-FRI")


def add_pivot_reference(frame):
    # Each confirmation row refers to the earlier pivot date. Only yesterday's
    # confirmed reference can be used at the next close.
    frame = frame.copy()
    frame["ref_price"] = frame.confirmed_swing_high.ffill().shift(1)
    positions = pd.Series(np.arange(len(frame)), index=frame.index)
    pivots = pd.to_datetime(frame.latest_swing_high_date)
    frame["ref_age"] = positions - pivots.map(positions)
    return frame


def add_indicators(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add causal daily and as-of-week indicators (no future bars are used)."""
    if frame.empty:
        return frame.copy()
    result = frame.copy().sort_index()
    settings = config["indicators"]
    periods = [int(x) for x in settings.get("sma_days", [10, 20, 50])]
    for period in periods:
        result[f"sma{period}"] = result["Close"].rolling(period, min_periods=period).mean()
    result["rsi14"] = rsi(result["Close"], int(settings.get("rsi_period", 14)))
    result["atr14"] = atr(result, int(settings.get("atr_period", 14)))
    atr_mean_days = int(settings.get("atr_mean_days", 60))
    result["atr14_mean60"] = result["atr14"].rolling(atr_mean_days, min_periods=atr_mean_days).mean()
    volume_days = int(settings.get("volume_mean_days", 20))
    result["volume20"] = result["Volume"].rolling(volume_days, min_periods=volume_days).mean()
    for period in [int(x) for x in settings.get("high_days", [20, 60])]:
        result[f"high{period}"] = result["High"].rolling(period, min_periods=period).max()
        result[f"high{period}_prev"] = result["High"].shift(1).rolling(period, min_periods=period).max()
    return_days = int(settings.get("return_days", 15))
    result["return15"] = result["Close"] / result["Close"].shift(return_days) - 1.0
    regime_settings = config.get("regime_filter", {})
    regime_return_days = int(regime_settings.get("return_lookback_sessions", 60))
    regime_high_days = int(regime_settings.get("high_lookback_sessions", 252))
    result["return60"] = result["Close"] / result["Close"].shift(regime_return_days) - 1.0
    result["high52w"] = result["High"].rolling(regime_high_days, min_periods=regime_high_days).max()
    result["close_position"] = (result["Close"] - result["Low"]) / (result["High"] - result["Low"]).replace(0, np.nan)
    result["distance60"] = (result["high60"] - result["Close"]) / result["high60"]
    result["volume_ratio"] = result["Volume"] / result["volume20"]
    result["day_return"] = result["Close"] / result["Close"].shift(1) - 1.0
    result["bearish_engulfing"] = (
        (result["Open"] >= result["Close"].shift(1))
        & (result["Close"] <= result["Open"].shift(1))
        & (result["Close"] < result["Open"])
        & (result["Open"].shift(1) < result["Close"].shift(1))
    )
    below = result["Close"] < result["sma20"]
    streaks: list[int] = []
    streak = 0
    for is_below in below.fillna(False):
        streak = streak + 1 if bool(is_below) else 0
        streaks.append(streak)
    result["below20_streak"] = streaks

    left = int(settings.get("swing_left", 5))
    right = int(settings.get("swing_right", 5))
    result["confirmed_swing_high"] = np.nan
    result["confirmed_swing_high_date"] = None
    result["confirmed_swing_high_rsi"] = np.nan
    result["confirmed_swing_low"] = np.nan
    result["confirmed_swing_low_date"] = None
    for pivot_idx in range(left, len(result) - right):
        low = pivot_idx - left
        high = pivot_idx + right + 1
        window = result.iloc[low:high]
        confirmation_idx = pivot_idx + right
        pivot_high = result["High"].iloc[pivot_idx]
        pivot_low = result["Low"].iloc[pivot_idx]
        # Equal extrema are resolved deterministically to the first occurrence.
        if pivot_high == window["High"].max() and (window["High"] == pivot_high).sum() == 1:
            result.iloc[confirmation_idx, result.columns.get_loc("confirmed_swing_high")] = pivot_high
            result.iloc[confirmation_idx, result.columns.get_loc("confirmed_swing_high_date")] = result.index[pivot_idx].date().isoformat()
            result.iloc[confirmation_idx, result.columns.get_loc("confirmed_swing_high_rsi")] = result["rsi14"].iloc[pivot_idx]
        if pivot_low == window["Low"].min() and (window["Low"] == pivot_low).sum() == 1:
            result.iloc[confirmation_idx, result.columns.get_loc("confirmed_swing_low")] = pivot_low
            result.iloc[confirmation_idx, result.columns.get_loc("confirmed_swing_low_date")] = result.index[pivot_idx].date().isoformat()

    result["c2_break_level"] = np.nan
    highs = []
    lows = []
    active_break = np.nan
    for idx in result.index:
        confirmed_low = result.at[idx, "confirmed_swing_low"]
        low_date = result.at[idx, "confirmed_swing_low_date"]
        if pd.notna(confirmed_low):
            lows.append((pd.Timestamp(low_date), float(confirmed_low)))
        confirmed_high = result.at[idx, "confirmed_swing_high"]
        high_date = result.at[idx, "confirmed_swing_high_date"]
        if pd.notna(confirmed_high):
            current_high = (pd.Timestamp(high_date), float(confirmed_high))
            if highs and current_high[1] < highs[-1][1]:
                between = [item for item in lows if highs[-1][0] < item[0] < current_high[0]]
                prior_lows = [item for item in lows if item[0] < current_high[0]]
                candidates = between or prior_lows
                if candidates:
                    active_break = candidates[-1][1]
            highs.append(current_high)
        result.at[idx, "c2_break_level"] = active_break

    result["latest_swing_high_rsi"] = result["confirmed_swing_high_rsi"].ffill().shift(1)
    result["latest_swing_high_date"] = result["confirmed_swing_high_date"].ffill().shift(1)
    result["swing_id"] = result["confirmed_swing_high_date"].ffill()
    result["swing_id"] = result["swing_id"].fillna(result.index[0].date().isoformat())
    result = _add_asof_week_indicators(result, int(settings.get("weekly_sma_period", 10)), int(settings.get("rsi_period", 14)))
    return add_pivot_reference(result)


def _add_asof_week_indicators(frame: pd.DataFrame, sma_period: int, rsi_period: int) -> pd.DataFrame:
    result = frame.copy()
    keys = _week_key(result.index)
    result["week_close"] = np.nan
    result["week_open"] = np.nan
    result["rsi14_week"] = np.nan
    result["sma10w"] = np.nan
    result["green_week_streak"] = 0
    completed: list[dict] = []
    streak = 0
    for key in keys.unique():
        rows = result.loc[keys == key]
        weekly_open = float(rows["Open"].iloc[0])
        for idx in rows.index:
            daily_rows = rows.loc[:idx]
            close = float(daily_rows["Close"].iloc[-1])
            history = completed + [{"Close": close}]
            closes = pd.Series([item["Close"] for item in history], dtype=float)
            rsi_value = rsi(closes, rsi_period).iloc[-1]
            sma_value = closes.rolling(sma_period, min_periods=sma_period).mean().iloc[-1]
            result.at[idx, "week_close"] = close
            result.at[idx, "week_open"] = weekly_open
            result.at[idx, "rsi14_week"] = rsi_value
            result.at[idx, "sma10w"] = sma_value
            current_green = close > weekly_open
            result.at[idx, "green_week_streak"] = streak + 1 if current_green else 0
        final_close = float(rows["Close"].iloc[-1])
        streak = streak + 1 if final_close > weekly_open else 0
        completed.append({"Close": final_close})
    return result


def mark_weekly_final_sessions(frame: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Mark each NYSE week's final session; holiday-shortened weeks are handled."""
    result = frame.copy()
    result["is_week_final"] = False
    if schedule.empty:
        return result
    # The schedule index is a session label (a calendar date), not an instant.
    session_dates = pd.DatetimeIndex(schedule.index)
    if session_dates.tz is not None:
        session_dates = session_dates.tz_localize(None)
    market_days = pd.DataFrame({"date": session_dates.normalize()})
    market_days["week"] = market_days["date"].dt.to_period("W-FRI")
    last_by_week = market_days.groupby("week")["date"].max()
    result["is_week_final"] = [
        date == last_by_week.get(date.to_period("W-FRI"), pd.NaT) for date in result.index
    ]
    return result
