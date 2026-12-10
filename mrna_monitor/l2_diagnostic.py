"""Isolated close-only L2 replay. Production entry points do not import this module."""

from copy import deepcopy
from datetime import timedelta

import numpy as np
import pandas as pd

from .indicators import add_indicators, mark_weekly_final_sessions
from .runtime import _market_schedule
from .signals import overheat_signals, regime_filter_status, reversal_signals
from .state import (
    _check_invalidations,
    _new_signals,
    empty_state,
    process_close,
    signal_swing_id,
)
from .study import market_groups

SCENARIOS = {
    "base": "现行规则",
    "a": "ARMED 加过期",
    "b": "仅 ARMED 入口",
    "c": "T8 不单报",
    "d": "T6 须突破近期参照高点",
    "e": "T7 改用已确认波段高点",
    "f": "参考筛选强制通过",
}
CODES = tuple(f"T{i}" for i in range(1, 9))
ARM_TIMEOUT = 20
PIVOT_MAX_AGE = 60
HORIZONS = (10, 20)


def prepare(prices, cfg):
    bars = pd.read_csv(prices, index_col="Date", parse_dates=["Date"])
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if bars.empty or not np.isfinite(bars[cols].to_numpy()).all():
        raise ValueError("Missing daily OHLCV")
    schedule = _market_schedule(
        cfg, bars.index[0].date(), bars.index[-1].date() + timedelta(days=7)
    )
    expected = schedule.loc[: bars.index[-1]].index
    if not bars.index.equals(expected):
        raise ValueError("Sessions are missing, duplicated or out of order")
    if (
        (bars.High < bars[["Open", "Close", "Low"]].max(axis=1))
        | (bars.Low > bars[["Open", "Close", "High"]].min(axis=1))
        | (bars.Low <= 0)
        | (bars.Volume < 0)
    ).any():
        raise ValueError("Inconsistent daily OHLCV")
    frame = mark_weekly_final_sessions(add_indicators(bars, cfg), schedule)
    frame["trend"] = market_groups(frame)
    return add_pivot_reference(frame)


def add_pivot_reference(frame):
    # Each confirmation row refers to the earlier pivot date. Only yesterday's
    # confirmed reference can be used at the next close.
    frame = frame.copy()
    frame["ref_price"] = frame.confirmed_swing_high.ffill().shift(1)
    positions = pd.Series(np.arange(len(frame)), index=frame.index)
    pivots = pd.to_datetime(frame.latest_swing_high_date)
    frame["ref_age"] = positions - pivots.map(positions)
    return frame


def arm_session(scenario, state, i, day, last_hot, hot, below50):
    if scenario == "a" and (
        below50 or (not hot and last_hot is not None and i - last_hot >= ARM_TIMEOUT)
    ):
        state.update(armed=False, armed_since=None)
        return None
    if hot:
        if not state["armed"]:
            state.update(armed=True, armed_since=day)
        return i
    return last_hot


def raw_reversals(frame, i, state, cfg, scenario):
    row = frame.iloc[i]
    armed = state["armed"]
    if scenario == "b" and not armed:
        return []
    rules = cfg["thresholds"]
    if scenario == "e":
        rules = dict(rules, reversal=dict(rules["reversal"], key_level=row.ref_price))
    codes = reversal_signals(frame, i, armed, state["armed_since"], rules)
    if (
        scenario == "d"
        and "T6" in codes
        and not (0 < row.ref_age <= PIVOT_MAX_AGE and row.High > row.ref_price)
    ):
        codes.remove("T6")
    return codes


def new_codes(state, raw, swing, day, ledger, scenario):
    if scenario == "c":
        fresh = [
            c for c in raw if state.get(ledger, {}).get(c, {}).get("swing_id") != swing
        ]
        if fresh == ["T8"]:
            return []
    return _new_signals(state, raw, swing, 2, day, ledger)


def replay_l2(frame, cfg, scenario="base"):
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    state = empty_state()
    last_hot = None
    records = []
    required = cfg["thresholds"]["overheat"]["required_count"]
    gate = cfg["thresholds"]["reversal"]["high60_distance_gate"]
    for i, (dt, row) in enumerate(frame.iterrows()):
        day = dt.date().isoformat()
        _check_invalidations(frame, i, state, cfg)
        if not state["armed"]:
            last_hot = None
        hot = len(overheat_signals(row, cfg["thresholds"])) >= required
        last_hot = arm_session(
            scenario, state, i, day, last_hot, hot, row.Close < row.sma50
        )
        raw = raw_reversals(frame, i, state, cfg, scenario)
        if not raw:
            continue
        swing = signal_swing_id(row, day)
        internal = new_codes(state, raw, swing, day, "internal_fired_l2", scenario)
        if internal:
            state["level2_events"].append(
                {
                    "date": day,
                    "signal_high": row.High,
                    "status": "active",
                    "internal_only": True,
                }
            )
            state["current_level"] = max(2, state["current_level"])
        passed, _ = regime_filter_status(row, cfg)
        if scenario == "f" and not passed:
            continue
        public = new_codes(state, raw, swing, day, "fired_signals", scenario)
        if public:
            since = state["armed_since"]
            age = i - frame.index.get_loc(pd.Timestamp(since)) if since else np.nan
            records.append(
                {
                    "scenario": scenario,
                    "date": dt,
                    "codes": "+".join(public),
                    "raw_codes": "+".join(raw),
                    "entry": "ARMED" if state["armed"] else "仅近高点",
                    "also_near": bool(row.distance60 < gate),
                    "armed_since": since,
                    "age": age,
                    "regime": passed,
                    "swing": swing,
                    "ref_date": row.latest_swing_high_date,
                    "ref_price": row.ref_price,
                    "ref_age": row.ref_age,
                    "close": row.Close,
                    "high": row.High,
                    "prior20": row.high20_prev,
                    "atr": row.atr14,
                    "trend": row.trend,
                }
            )
    return records


def verify_production(frame, cfg, records, *, filtered=False):
    expected = []
    state = empty_state()
    for i in range(len(frame)):
        events = process_close(frame, i, state, cfg, filter_l2_for_backtest=filtered)
        for event in events:
            if event["type"] == "level2":
                expected.append(
                    (event["date"], "+".join(event["signals"]), state["armed_since"])
                )
    actual = [
        (r["date"].date().isoformat(), r["codes"], r["armed_since"]) for r in records
    ]
    if actual != expected:
        raise ValueError(
            "Audit replay differs from production L2 dates, codes or arming history"
        )


def ranges(cfg, last):
    study = cfg["backtest"]["study"]
    return {
        "训练": (pd.Timestamp(study["train_start"]), pd.Timestamp(study["train_end"])),
        "验证": (pd.Timestamp(study["test_start"]), last),
    }


def run_replays(frame, cfg):
    cfg = deepcopy(cfg)
    cfg["path_study"]["historical"] = True
    sample = frame.loc[cfg["backtest"]["study"]["train_start"] :]
    rows = []
    for name in SCENARIOS:
        batch = replay_l2(sample, cfg, name)
        if name in ("base", "f"):
            verify_production(sample, cfg, batch, filtered=name == "f")
        rows.extend(batch)
    return pd.DataFrame(rows)
