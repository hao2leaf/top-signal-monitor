"""Historical MRNA equity replay for the frozen research reports."""
import json
import logging
from pathlib import Path

import pandas as pd

from .heartbeat import write_json
from .l3_policy import reset_below_sma200
from .l3_rules import depth_required, eligibility, strong_pullback, switches
from .signals import (
    arming_status,
    confirmation_signals,
    overheat_signals,
    regime_filter_status,
    reversal_signals,
)

LOGGER = logging.getLogger(__name__)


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
    write_json(path, state)


def signal_swing_id(row: pd.Series, fallback: str) -> str:
    value = row.get("swing_id")
    if value is None or pd.isna(value):
        return fallback
    return str(value)


def _new_signals(state: dict, names: list[str], swing_id: str, level: int, session_date: str,
                 ledger="fired_signals", status="triggered") -> list[str]:
    new = []
    fired = state.setdefault(ledger, {})
    for name in names:
        previous = fired.get(name, {})
        if previous.get("swing_id") == swing_id:
            continue
        fired[name] = {"swing_id": swing_id, "date": session_date, "level": level}
        state.setdefault("signal_log", []).append(
            {"signal": name, "swing_id": swing_id, "date": session_date, "level": level, "status": status}
        )
        new.append(name)
    return new


def log_suppressed_signals(state: dict, groups: dict, swing_id: str, session_date: str, regime_metrics: dict) -> None:
    """Persist signal hits rejected by the regime gate without making them active."""
    level_for_group = {"level1": 1, "level2": 2, "level3": 3}
    log = state.setdefault("signal_log", [])
    existing = {
        (item.get("date"), item.get("signal"), item.get("status"))
        for item in log
    }
    added = []
    for group, names in groups.items():
        for name in names:
            key = (session_date, name, "suppressed_by_regime")
            if key in existing:
                continue
            log.append({
                "signal": name,
                "swing_id": swing_id,
                "date": session_date,
                "level": level_for_group[group],
                "status": "suppressed_by_regime",
                "regime": regime_metrics,
            })
            existing.add(key)
            added.append(name)
    if added:
        LOGGER.info("Regime filter suppressed %s on %s; recorded in signal_log", ", ".join(added), session_date)


def _age_in_sessions(index: pd.DatetimeIndex, event_date: str, current_date: str) -> int | None:
    try:
        first = int(index.get_loc(pd.Timestamp(event_date)))
        current = int(index.get_loc(pd.Timestamp(current_date)))
        return current - first
    except KeyError:
        return None


def _check_invalidations(frame: pd.DataFrame, index: int, state: dict, config: dict) -> list[dict]:
    row = frame.iloc[index]
    today = frame.index[index].date().isoformat()
    limit = int(config["thresholds"]["invalidation"]["trading_sessions"])
    notices = []
    close = float(row["Close"])
    reset = False
    for event in state.get("level2_events", []) + state.get("published_l2", []):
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
            if not event.get("publication_only"):
                reset = True
            if event.get("internal_only"):
                continue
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
    if reset:
        state["current_level"] = 0
        state["armed"] = False
        state["armed_since"] = None
        state["armed_signals"] = []
        state.pop("armed_last_hot", None)
    return notices


def process_close(frame: pd.DataFrame, index: int, state: dict, config: dict, *,
                  filter_l2_for_backtest: bool = False, on_sma200_disarm=None) -> list[dict]:
    """Apply one completed-session bar and return alert events."""
    row = frame.iloc[index]
    session_date = frame.index[index].date().isoformat()
    if state.get("last_processed_date") == session_date:
        return []
    alerts = _check_invalidations(frame, index, state, config)
    overheat = overheat_signals(row, config["thresholds"])
    would_arm, last_hot = arming_status(frame, index, state, overheat, config["thresholds"])
    if "inactive_sessions" in config["thresholds"]["overheat"]:
        if would_arm:
            state["armed_last_hot"] = last_hot
        else:
            state.update(armed=False, armed_since=None, armed_signals=[])
            state.pop("armed_last_hot", None)
    armed_since_for_eval = (
        state.get("armed_since") if state.get("armed", False)
        else session_date if would_arm
        else None
    )
    reversal = reversal_signals(
        frame,
        index,
        would_arm,
        armed_since_for_eval,
        config["thresholds"],
    )
    opts = switches(config)
    confirmation = confirmation_signals(row, config["thresholds"])
    if opts and opts.strong_pullback and strong_pullback(frame, index):
        confirmation.append("C4")
    regime_passes, regime_metrics = regime_filter_status(row, config)
    swing_id = signal_swing_id(row, session_date)
    confirmation_cfg = config["thresholds"]["confirmation"]
    legacy = "drawdown_for_instruction" in confirmation_cfg and "min_high60_drawdown" not in confirmation_cfg
    split = config.get("regime_filter", {}).get("scope", "all_levels" if legacy else "l2_notifications") == "l2_notifications"
    if not regime_passes and not split:
        level1 = overheat if would_arm and not state.get("armed", False) else []
        level2 = reversal
        level3 = confirmation if int(state.get("current_level", 0)) >= 2 else []
        groups = {"level1": level1, "level2": level2, "level3": level3}
        log_suppressed_signals(state, groups, swing_id, session_date, regime_metrics)
        if config.get("level_reset_below_sma200", False):
            reset_below_sma200(state, row["Close"], row.get("sma200", float("nan")), on_sma200_disarm)
        state["last_processed_date"] = session_date
        return alerts

    if would_arm and not state.get("armed", False):
        state["armed"] = True
        state["armed_since"] = session_date
        state["armed_signals"] = list(overheat)
        state["current_level"] = max(int(state.get("current_level", 0)), 1)
        new_overheat = _new_signals(state, overheat, swing_id, 1, session_date)
        if new_overheat and not split:
            alerts.append({"type": "level1", "level": 1, "signals": new_overheat, "date": session_date, "swing_id": swing_id})

    if split and "internal_fired_l2" not in state:
        state["internal_fired_l2"] = {k: v.copy() for k, v in state["fired_signals"].items() if k.startswith("T")}
    new_reversal = _new_signals(state, reversal, swing_id, 2, session_date,
                                "internal_fired_l2" if split else "fired_signals",
                                "internal" if split else "triggered")
    if new_reversal:
        state["current_level"] = max(int(state.get("current_level", 0)), 2)
        event = {
            "date": session_date,
            "signals": new_reversal,
            "signal_high": float(row["High"]),
            "swing_id": swing_id,
            "status": "active",
            "internal_only": split,
        }
        if opts and opts.label_l2_strength:
            event["strength"] = "强" if would_arm else "弱"
        state.setdefault("level2_events", []).append(event)
    public = new_reversal
    if split:
        public = []
        if not filter_l2_for_backtest or regime_passes:
            public = _new_signals(state, reversal, swing_id, 2, session_date)
            if public:
                state.setdefault("published_l2", []).append({
                    "date": session_date, "signals": public, "signal_high": float(row["High"]),
                    "swing_id": swing_id, "status": "active", "publication_only": True,
                })
        elif new_reversal:
            log_suppressed_signals(state, {"level2": new_reversal}, swing_id, session_date, regime_metrics)
    if public:
        notice = {"type": "level2", "level": 2, "signals": public, "date": session_date, "swing_id": swing_id}
        if opts and opts.label_l2_strength:
            notice["strength"] = "强" if would_arm else "弱"
        alerts.append(notice)

    # Invalidation and original L2 grants happen first. A sub-SMA close then clears
    # even a same-session grant, before any C code is consumed.
    if config.get("level_reset_below_sma200", False) and reset_below_sma200(
        state, row["Close"], row.get("sma200", float("nan")), on_sma200_disarm
    ):
        state["last_processed_date"] = session_date
        return alerts

    qualified = int(state.get("current_level", 0)) >= 2
    if opts and opts.eligibility_sessions:
        qualified = eligibility(frame, index, state, bool(new_reversal), opts.eligibility_sessions)
    threshold = depth_required(row, confirmation_cfg.get("min_high60_drawdown", 0.15), opts)
    depth_ok = not split or row.get("distance60", float("nan")) >= threshold
    if qualified and depth_ok:
        path_cfg = config.get("path_study", {})
        if confirmation and path_cfg and (path_cfg.get("historical") or session_date >= path_cfg["effective_from"]):
            above = row.get("Close", float("nan")) > row.get("sma200", float("nan"))
            slope_ok = not path_cfg["require_positive_slope"] or row.get("sma200_slope20", float("nan")) > 0
            if not (above and slope_ok):
                state["signal_log"].append({"date": session_date, "level": 3, "signals": list(confirmation),
                                                "status": "blocked_by_sma200", "swing_id": swing_id})
                confirmation = []
        new_confirmation = _new_signals(state, confirmation, swing_id, 3, session_date)
        if new_confirmation:
            state["current_level"] = 3
            alerts.append({"type": "level3", "level": 3, "signals": new_confirmation, "date": session_date, "swing_id": swing_id})

    state["last_processed_date"] = session_date
    return alerts
