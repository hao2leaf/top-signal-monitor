"""R2 close signals. The same replay is used for history, live closes and a temporary preview."""

import numpy as np
import pandas as pd

from .indicators import add_indicators, mark_weekly_final_sessions
from .signals import arming_status, confirmation_signals, overheat_signals, regime_filter_status, reversal_signals


def prior_above_count(close, sma20):
    valid = np.isfinite(close) & np.isfinite(sma20)
    above = close.gt(sma20).astype(float).where(valid)
    return above.shift(1).rolling(10, min_periods=10).sum()


def prepare(bars, schedule, config):
    full = mark_weekly_final_sessions(add_indicators(bars, config), schedule)
    full["prior_above"] = prior_above_count(full.Close, full.sma20)
    return full.loc[config["study_start"]:]


def empty_state():
    return {"armed": False, "armed_since": None, "armed_last_hot": None, "level": 0,
            "fired": {}, "l2_watch": [], "l3_watch": [], "clusters": {}}


def reset(state):
    state.update(armed=False, armed_since=None, armed_last_hot=None, level=0)


def fresh(state, codes, swing):
    new = [code for code in codes if state["fired"].get(code) != swing]
    state["fired"].update(dict.fromkeys(new, swing))
    return new


def step(frame, i, state, config):
    bar = frame.iloc[i]
    day = frame.index[i].date().isoformat()
    swing = str(bar.swing_id)
    thresholds = config["thresholds"]
    events = []

    def emit(level, codes):
        previous = state["clusters"].get(level)
        head = day if previous is None or i - previous[0] > 10 else previous[1]
        state["clusters"][level] = (i, head)
        event = {"kind": level, "codes": list(codes), "cluster": head,
                 "swing": swing, "drawdown": float(bar.distance60) if pd.notna(bar.distance60) else None}
        events.append(event)
        return event

    active = []
    for start, source, high in state["l2_watch"]:
        if i - start <= thresholds["invalidation"]["trading_sessions"]:
            if bar.Close > high:
                events.append({"kind": "L2失效", "source": source, "reference": high})
                reset(state)
            else:
                active.append((start, source, high))
    state["l2_watch"] = active
    active = []
    for source, low in state["l3_watch"]:
        if bar.Close < low:
            events.append({"kind": "L3跌破信号低点", "source": source, "reference": low})
        else:
            active.append((source, low))
    state["l3_watch"] = active

    hot = overheat_signals(bar, thresholds)
    armed, last_hot = arming_status(frame, i, state, hot, thresholds)
    since = state["armed_since"] if state["armed"] else (day if armed else None)
    reversal = reversal_signals(frame, i, armed, since, thresholds)
    state.update(armed=armed, armed_since=since if armed else None, armed_last_hot=last_hot if armed else None)
    if armed:
        state["level"] = max(state["level"], 1)
    new = fresh(state, reversal, swing)
    if new:
        state["level"] = max(state["level"], 2)
        state["l2_watch"].append((i, day, float(bar.High)))
        event = emit("L2", new)
        passed, metrics = regime_filter_status(bar, config)
        event.update(screen=passed, near_high=metrics["near_52w_high"], growth=metrics["growth_ok"],
                     high=float(bar.High), metrics=metrics)
    if bar.Close < bar.sma200:
        if state["armed"]:
            events.append({"kind": "收破SMA200清级", "reference": float(bar.sma200)})
        reset(state)
        return events
    if state["level"] >= 2 and bar.Close > bar.sma200 and bar.distance60 >= thresholds["confirmation"]["min_high60_drawdown"]:
        candidate = fresh(state, confirmation_signals(bar, thresholds), swing)
        if candidate:
            state["level"] = 3
            # Consume each new confirmation in its original swing even when R2 excludes this date.
            if pd.notna(bar.prior_above) and bar.prior_above >= 4:
                event = emit("L3", candidate)
                event.update(above=int(bar.prior_above), low=float(bar.Low), sma200=float(bar.sma200))
                state["l3_watch"].append((day, float(bar.Low)))
    return events


def replay(bars, schedule, config, record_from):
    frame = prepare(bars, schedule, config)
    state, sessions = empty_state(), {}
    for i, timestamp in enumerate(frame.index):
        events = step(frame, i, state, config)
        day = timestamp.date().isoformat()
        if day >= record_from:
            sessions[day] = {"close": float(frame.Close.iat[i]), "events": events}
    return sessions
