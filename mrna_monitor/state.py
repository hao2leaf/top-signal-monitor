import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .signals import confirmation_signals, overheat_signals, reversal_signals


def empty_state() -> dict:
    return {
        "schema_version": 1,
        "current_level": 0,
        "armed": False,
        "armed_since": None,
        "armed_signals": [],
        "fired_signals": {},
        "signal_log": [],
        "level2_events": [],
        "invalidations": [],
        "provisional": [],
        "last_processed_date": None,
    }


def load_state(path: str) -> dict:
    target = Path(path)
    if not target.exists():
        return empty_state()
    with target.open("r", encoding="utf-8") as stream:
        state = json.load(stream)
    defaults = empty_state()
    defaults.update(state)
    return defaults


def save_state(path: str, state: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temp.replace(target)


def signal_swing_id(row: pd.Series, fallback: str) -> str:
    value = row.get("swing_id")
    if value is None or pd.isna(value):
        return fallback
    return str(value)


def _new_signals(state: dict, names: List[str], swing_id: str, level: int, session_date: str) -> List[str]:
    new = []
    fired = state.setdefault("fired_signals", {})
    for name in names:
        previous = fired.get(name, {})
        if previous.get("swing_id") == swing_id:
            continue
        fired[name] = {"swing_id": swing_id, "date": session_date, "level": level}
        state.setdefault("signal_log", []).append(
            {"signal": name, "swing_id": swing_id, "date": session_date, "level": level}
        )
        new.append(name)
    return new


def _age_in_sessions(index: pd.DatetimeIndex, event_date: str, current_date: str) -> Optional[int]:
    try:
        first = int(index.get_loc(pd.Timestamp(event_date)))
        current = int(index.get_loc(pd.Timestamp(current_date)))
        return current - first
    except KeyError:
        return None


def _check_invalidations(frame: pd.DataFrame, index: int, state: dict, config: dict) -> List[dict]:
    row = frame.iloc[index]
    today = frame.index[index].date().isoformat()
    limit = int(config["thresholds"]["invalidation"]["trading_sessions"])
    notices = []
    close = float(row["Close"])
    for event in state.get("level2_events", []):
        if event.get("status") != "active" or event.get("date") == today:
            continue
        age = _age_in_sessions(frame.index, event.get("date", ""), today)
        if age is None:
            # Older state outside the loaded lookback cannot still be inside its window.
            event["status"] = "expired"
            continue
        if age > limit:
            event["status"] = "expired"
            event["age_sessions"] = age
        elif age > 0 and close > float(event["signal_high"]):
            event["status"] = "invalidated"
            event["age_sessions"] = age
            event["invalidated_date"] = today
            state.setdefault("invalidations", []).append(
                {"date": today, "signal_date": event["date"], "signal_high": event["signal_high"], "age_sessions": age}
            )
            notices.append(
                {
                    "type": "invalidation",
                    "level": int(state.get("current_level", 2)),
                    "signals": event.get("signals", []),
                    "date": today,
                    "signal_date": event["date"],
                    "signal_high": event["signal_high"],
                    "age_sessions": age,
                }
            )
    if notices:
        state["current_level"] = 0
        state["armed"] = False
        state["armed_since"] = None
        state["armed_signals"] = []
    return notices


def process_close(frame: pd.DataFrame, index: int, state: dict, config: dict) -> List[dict]:
    """Apply one completed-session bar and return alert events."""
    row = frame.iloc[index]
    session_date = frame.index[index].date().isoformat()
    if state.get("last_processed_date") == session_date:
        return []
    alerts = _check_invalidations(frame, index, state, config)
    overheat = overheat_signals(row, config["thresholds"])
    required = int(config["thresholds"]["overheat"]["required_count"])
    if not state.get("armed", False) and len(overheat) >= required:
        state["armed"] = True
        state["armed_since"] = session_date
        state["armed_signals"] = list(overheat)
        state["current_level"] = max(int(state.get("current_level", 0)), 1)
        swing_id = signal_swing_id(row, session_date)
        new_overheat = _new_signals(state, overheat, swing_id, 1, session_date)
        if new_overheat:
            alerts.append({"type": "level1", "level": 1, "signals": new_overheat, "date": session_date, "swing_id": swing_id})

    swing_id = signal_swing_id(row, session_date)
    reversal = reversal_signals(frame, index, bool(state.get("armed")), state.get("armed_since"), config["thresholds"])
    new_reversal = _new_signals(state, reversal, swing_id, 2, session_date)
    if new_reversal:
        state["current_level"] = max(int(state.get("current_level", 0)), 2)
        event = {
            "date": session_date,
            "signals": new_reversal,
            "signal_high": float(row["High"]),
            "swing_id": swing_id,
            "status": "active",
        }
        state.setdefault("level2_events", []).append(event)
        alerts.append({"type": "level2", "level": 2, "signals": new_reversal, "date": session_date, "swing_id": swing_id})

    confirmation = confirmation_signals(row, config["thresholds"])
    if int(state.get("current_level", 0)) >= 2:
        new_confirmation = _new_signals(state, confirmation, swing_id, 3, session_date)
        if new_confirmation:
            state["current_level"] = 3
            alerts.append({"type": "level3", "level": 3, "signals": new_confirmation, "date": session_date, "swing_id": swing_id})

    state["last_processed_date"] = session_date
    return alerts
