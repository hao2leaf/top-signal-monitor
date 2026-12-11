"""Historical MRNA equity rule comparisons."""
from copy import deepcopy

import pandas as pd

from .l2_diagnostic_stats import ALERT_RADIUS, cluster_marks
from .state import empty_state, process_close

VALIDATION_PEAKS = {"2024-01-08", "2024-05-24", "2025-07-23", "2026-03-04"}


def replay(frame, config):
    config = deepcopy(config)
    config["path_study"]["historical"] = True
    state = empty_state()
    trace = {"L2": {}, "L3候选": {}}
    for i in range(len(frame)):
        for event in process_close(frame, i, state, config):
            day, signals = event["date"], event["signals"]
            if event["type"] == "level2":
                trace["L2"][day] = signals
            elif event["type"] == "level3":
                trace["L3候选"][day] = signals
    return trace, state


def statistics(frame, trace, periods, outcomes_by_day, peaks, gap):
    days = pd.to_datetime(list(trace["L2"]))
    events = pd.DataFrame({"date": days, "scenario": "paired"})
    if events.empty:
        events["head"] = pd.Series(dtype=bool)
    else:
        events = cluster_marks(events, frame.index, gap)
    results = {}
    for split, (start, end) in periods.items():
        sample = events[events.date.between(start, end)]
        outcomes_split = outcomes_by_day.loc[sample.date]
        rates = {
            f: (int(outcomes_split[f].sum()), int(outcomes_split[f].count()))
            for f in ("down10", "valid_high", "valid_prior20")
        }
        matched = {}
        slots = frame.index.get_indexer(sample.date)
        for day in peaks[peaks.split == split].peak:
            pivot = frame.index.get_loc(pd.Timestamp(day))
            near = slots[abs(slots - pivot) <= ALERT_RADIUS]
            matched[day] = (
                (frame.index[near[0]].date().isoformat(), int(near[0] - pivot))
                if len(near)
                else None
            )
        delays = [hit[1] for hit in matched.values() if hit is not None]
        results[split] = dict(
            rates,
            days=len(sample),
            clusters=int(sample["head"].sum()),
            peaks=matched,
            delay=sum(delays) / len(delays) if delays else None,
        )
    return results


def gate(old, new, old_records, new_records):
    peaks = new["验证"]["peaks"]
    return (
        VALIDATION_PEAKS == set(peaks)
        and all(peaks.values())
        and bool(new["训练"]["peaks"].get("2021-08-10")),
        new["验证"]["days"] <= old["验证"]["days"],
        all(
            set(signals) <= set(new_records.get(day, ()))
            for day, signals in old_records.items()
        ),
    )


def differences(previous, current):
    rows = []
    for kind in previous:
        old, new = previous[kind], current[kind]
        for day in sorted(old.keys() | new.keys()):
            if old.get(day) == new.get(day):
                continue
            change = (
                "新增" if day not in old else "删除" if day not in new else "代码变化"
            )
            rows.append(
                (
                    kind,
                    change,
                    day,
                    "+".join(old.get(day, [])),
                    "+".join(new.get(day, [])),
                )
            )
    return pd.DataFrame(rows, columns=["类型", "变化", "日期", "现行代码", "组合代码"])


def migrate_internal(live, rebuilt, start):
    """Preserve recorded deliveries when rebuilding historical equity state."""
    through = rebuilt["last_processed_date"]
    if not through or live.get("last_processed_date") != through:
        raise ValueError("实盘已处理日期与回放截止日不同，请先对齐行情和状态")
    if live.get("provisional"):
        raise ValueError("尚有待收盘确认的盘中预判，请在收盘确认后迁移")
    result = deepcopy(live)
    for key in (
        "current_level",
        "armed",
        "armed_since",
        "armed_signals",
        "fired_signals",
        "internal_fired_l2",
        "level2_events",
    ):
        result[key] = deepcopy(rebuilt[key])
    result["armed_last_hot"] = rebuilt.get("armed_last_hot")
    result["rule_replay"] = {"rules": "a+d+e", "from": start, "through": through}
    return result
