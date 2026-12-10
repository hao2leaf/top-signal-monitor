import math

import pandas as pd


def _num(row: pd.Series, key: str, default=float("nan")) -> float:
    try:
        value = float(row.get(key, default))
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def overheat_signals(row: pd.Series, thresholds: dict) -> list[str]:
    rules = thresholds["overheat"]
    found = []
    close, sma50 = _num(row, "Close"), _num(row, "sma50")
    if sma50 > 0 and close / sma50 - 1.0 >= float(rules["sma50_premium"]):
        found.append("O1")
    if _num(row, "rsi14") >= float(rules["daily_rsi"]) or _num(row, "rsi14_week") >= float(rules["weekly_rsi"]):
        found.append("O2")
    if _num(row, "return15") >= float(rules["return_15d"]):
        found.append("O3")
    if _num(row, "green_week_streak") >= int(rules["consecutive_green_weeks"]):
        found.append("O4")
    atr_value, atr_mean = _num(row, "atr14"), _num(row, "atr14_mean60")
    if atr_mean > 0 and atr_value >= float(rules["atr_multiple"]) * atr_mean:
        found.append("O5")
    return found


def arming_status(frame, index, state, overheat, thresholds):
    rules = thresholds["overheat"]
    hot = len(overheat) >= int(rules["required_count"])
    armed = bool(state.get("armed"))
    timeout = rules.get("inactive_sessions")
    if timeout is None:
        return armed or hot, None
    row = frame.iloc[index]
    if _num(row, "Close") < _num(row, "sma50"):
        return False, None
    if hot:
        return True, frame.index[index].date().isoformat()
    last_hot = state.get("armed_last_hot") or state.get("armed_since")
    if not armed or not last_hot:
        return False, None
    # A date older than the lookback has at least the visible sessions as its age.
    first = frame.index.searchsorted(pd.Timestamp(last_hot), side="right") - 1
    if index - first >= int(timeout):
        return False, None
    return True, last_hot


def reversal_signals(
    frame: pd.DataFrame, index: int, armed: bool, armed_since: str, thresholds: dict
) -> list[str]:
    if index < 1:
        return []
    row, prev = frame.iloc[index], frame.iloc[index - 1]
    rules = thresholds["reversal"]
    distance = _num(row, "distance60")
    if not armed and not distance < float(rules["high60_distance_gate"]):
        return []
    found = []
    high, _low, close = _num(row, "High"), _num(row, "Low"), _num(row, "Close")
    high20, prev_high20 = _num(row, "high20"), _num(row, "high20_prev")
    volume_ratio = _num(row, "volume_ratio")
    close_position = _num(row, "close_position")
    is_20d_high = high > prev_high20
    if high >= high20 and close_position <= float(rules["t1_close_position_max"]) and volume_ratio >= float(rules["t1_volume_multiple"]):
        found.append("T1")
    bearish_engulfing = row.get("bearish_engulfing", False)
    if pd.isna(bearish_engulfing):
        bearish_engulfing = False
    if (is_20d_high and close < _num(prev, "Low")) or bool(bearish_engulfing):
        found.append("T2")
    previous_close = _num(prev, "Close")
    if _num(row, "Open") >= previous_close * (1.0 + float(rules["t3_gap_up"])) and close < previous_close:
        found.append("T3")
    if distance < float(rules["t4_high60_distance_max"]) and _num(row, "day_return") <= -float(rules["t4_daily_drop"]) and volume_ratio >= float(rules["t4_volume_multiple"]):
        found.append("T4")
    if _num(row, "Open") <= _num(prev, "Low") * (1.0 - float(rules["t5_gap_down"])) and close < _num(prev, "Low"):
        found.append("T5")
    last_swing_rsi = _num(row, "latest_swing_high_rsi")
    age_limit = rules.get("t6_max_pivot_age")
    recent_breakout = age_limit is None or (
        0 < _num(row, "ref_age") <= age_limit and high > _num(row, "ref_price")
    )
    if recent_breakout and is_20d_high and math.isfinite(last_swing_rsi) and _num(row, "rsi14") <= last_swing_rsi - float(rules["t6_rsi_divergence"]):
        found.append("T6")
    key_level = float(rules["key_level"]) if "key_level" in rules else _num(row, "ref_price")
    if high > key_level and close < key_level * (1.0 - float(rules["t7_close_below_key_level"])):
        found.append("T7")
    date = frame.index[index].date().isoformat()
    sma10 = _num(row, "sma10")
    if armed and armed_since and date > armed_since and close < sma10:
        found.append("T8")
    return found


def confirmation_signals(row: pd.Series, thresholds: dict) -> list[str]:
    rules = thresholds["confirmation"]
    found = []
    if _num(row, "below20_streak") >= int(rules["sma20_below_sessions"]):
        found.append("C1")
    break_level, close = _num(row, "c2_break_level"), _num(row, "Close")
    if math.isfinite(break_level) and close < break_level:
        found.append("C2")
    if bool(row.get("is_week_final", False)) and _num(row, "week_close") < _num(row, "sma10w"):
        found.append("C3")
    return found


def regime_filter_status(row: pd.Series, config: dict):
    """Return whether the parabolic regime gate passes and its audit metrics."""
    settings = config.get("regime_filter", {})
    if not settings.get("enabled", False):
        return True, {"enabled": False, "growth_ok": True, "near_52w_high": True}

    close = _num(row, "Close")
    sma50 = _num(row, "sma50")
    return60 = _num(row, "return60")
    high52w = _num(row, "high52w")
    premium = close / sma50 - 1.0 if sma50 > 0 and math.isfinite(close) else float("nan")
    distance = (high52w - close) / high52w if high52w > 0 and math.isfinite(close) else float("nan")
    premium_min = float(settings.get("min_sma50_premium", 0.30))
    return_min = float(settings.get("min_return", 0.80))
    distance_max = float(settings.get("max_distance_from_52w_high", 0.15))
    growth_ok = premium >= premium_min or return60 >= return_min
    near_high = distance <= distance_max
    metrics = {
        "enabled": True,
        "min_sma50_premium": premium_min,
        "min_return": return_min,
        "max_distance_from_52w_high": distance_max,
        "sma50_premium": premium if math.isfinite(premium) else None,
        "return60": return60 if math.isfinite(return60) else None,
        "distance_from_52w_high": distance if math.isfinite(distance) else None,
        "growth_ok": bool(growth_ok),
        "near_52w_high": bool(near_high),
    }
    return bool(growth_ok and near_high), metrics


def evaluate_conditions(frame: pd.DataFrame, index: int, state: dict, config: dict) -> dict[str, list[str]]:
    row = frame.iloc[index]
    overheat = overheat_signals(row, config["thresholds"])
    would_arm, _ = arming_status(frame, index, state, overheat, config["thresholds"])
    reversal = reversal_signals(
        frame,
        index,
        would_arm,
        state.get("armed_since") or frame.index[index].date().isoformat(),
        config["thresholds"],
    )
    confirmation = confirmation_signals(row, config["thresholds"])
    return {"overheat": overheat, "reversal": reversal, "confirmation": confirmation}
