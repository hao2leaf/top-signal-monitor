"""Compare the frozen MRNA closing rules and optionally rebuild live internal state."""

import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd

from .config import load_config
from .l2_diagnostic import baseline_config, prepare, ranges
from .l2_diagnostic_stats import ALERT_RADIUS, cluster_marks, outcomes
from .paper import mark_positions, prepare_entry
from .path_options import add_path_features
from .state import empty_state, load_state, process_close, save_state

FROZEN = Path("reports/l2_diagnostics")
OUTPUT = Path("reports/l2_combined")
VALIDATION_PEAKS = {"2024-01-08", "2024-05-24", "2025-07-23", "2026-03-04"}


def replay(frame, config):
    config = deepcopy(config)
    config["path_study"]["historical"] = True
    state = empty_state()
    trace = {"L2": {}, "L3候选": {}, "已记录L3": {}}
    for i in range(len(frame)):
        for event in process_close(frame, i, state, config):
            day, signals = event["date"], event["signals"]
            if event["type"] == "level2":
                trace["L2"][day] = signals
            elif event["type"] == "level3":
                trace["L3候选"][day] = signals
                # mark_positions advances through every intervening close before entry.
                as_of = frame.iloc[: i + 1]
                mark_positions(state, as_of)
                if prepare_entry(state, as_of, signals, config):
                    trace["已记录L3"][day] = signals
    mark_positions(state, frame)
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
    """Preserve actual deliveries and paper holdings. No notification code is called."""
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


def pct(pair):
    k, n = pair
    return f"{k}/{n}（{k / n:.1%}）" if n else "无完整观察"


def write_report(metrics, traces, states, flags, diffs, frame):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    l2 = diffs[diffs["类型"] == "L2"]
    l3 = diffs[diffs["类型"] != "L2"]
    for rows, target in ((l2, "l2_changes.csv"), (l3, "l3_changes.csv")):
        rows.to_csv(OUTPUT / target, index=False, encoding="utf-8-sig")
    old, new = traces
    lines = [
        "# MRNA 收盘预警组合回测",
        "",
        f"截至 {frame.index[-1].date()}。三项上线标准依次为验证期四个顶部和 2021 年 8 月顶部全部命中、"
        "验证期 L2 提醒日数不增、逐日保留旧规则已记录的所有 L3 及对应 C 代码。"
        + "检验结果为"
        + "、".join("通过" if hit else "未通过" for hit in flags)
        + "。",
        "",
        "| 指标 | 训练·原规则 | 训练·组合 | 验证·原规则 | 验证·组合 |",
        "|---|---:|---:|---:|---:|",
    ]
    cols = [m[split] for split in ("训练", "验证") for m in metrics]

    def table_row(label, values):
        lines.append("| " + " | ".join([label, *values]) + " |")

    table_row("L2 提醒日 / 簇", [f"{c['days']} / {c['clusters']}" for c in cols])
    for field, title in (
        ("down10", "10 日看跌方向胜率"),
        ("valid_high", "10 日未失效 · 当日高点"),
        ("valid_prior20", "10 日未失效 · 前 20 日高点"),
    ):
        table_row(title, [pct(c[field]) for c in cols])
    table_row(
        "命中顶部",
        [
            f"{sum(bool(p) for p in c['peaks'].values())}/{len(c['peaks'])}"
            for c in cols
        ],
    )
    table_row(
        "平均首报延迟（交易日）",
        [f"{c['delay']:+.2f}" if c["delay"] is not None else "—" for c in cols],
    )
    lines += [
        "",
        ("训练期为 2020–2022 年，验证期自 2024 年起。2023 年连续回放以承接状态。"
        "同级相邻提醒间隔 ≤10 个交易日合为一簇。胜率按提醒日计算，第 10 日收盘严格低于信号收盘为胜。"
        "两种未失效率分别要求未来 10 个收盘均未高于信号日最高价、信号前 20 日最高价。"
        "只使用所在区间内有完整观察的日期。首报取峰前后各 10 个交易日内最早提醒，负数为提前，均值按命中顶部计算。"),
        "",
    ]
    for split in ("训练", "验证"):
        marks = []
        for peak, hit in metrics[1][split]["peaks"].items():
            marks.append(f"{peak} → {hit[0]}（{hit[1]:+d}）" if hit else f"{peak} 漏报")
        lines += [f"{split}期组合规则的峰日 → 首报日为" + "、".join(marks) + "。", ""]
    lines += ["## L2 日期差异", ""]
    for status in ("删除", "新增", "代码变化"):
        subset = l2[l2["变化"] == status]
        detail = [
            f"{d}（{left or '无'} → {right or '无'}）"
            for _, _, d, left, right in subset.itertuples(index=False, name=None)
        ]
        lines += [
            f"- {status} {len(detail)} 个提醒日。"
            + "、".join(detail)
            + ("。" if detail else "")
        ]
    lines += [
        "",
        "[L2 逐日差异 CSV](l2_changes.csv)",
        "",
        "## L3 日期差异",
        "",
        ("候选指内部级别、回撤、C 条件、SMA200 和波段去重均已通过的收盘。"
        "已记录指再通过同簇仓位和合约可建性检查的历史模拟记录。两套规则使用同一份冻结的训练模型。"),
        "",
    ]
    for kind in ("L3候选", "已记录L3"):
        subset = l3[l3["类型"] == kind]
        pieces = []
        for status in ("新增", "删除", "代码变化"):
            cells = [
                f"{d}（{right or left}）"
                for _, _, d, left, right in subset[subset["变化"] == status].itertuples(
                    index=False, name=None
                )
            ]
            pieces.append(status + (" " + "、".join(cells) if cells else " 0"))
        lines.append(
            f"- {kind} {len(old[kind])} → {len(new[kind])}。" + "。".join(pieces) + "。"
        )
    lines += [
        "",
        "[L3 逐日差异 CSV](l3_changes.csv)",
        "",
        "## 截止日收盘的内部状态",
        "",
    ]
    for label, state in zip(("原规则", "组合"), states):
        watches = [
            f"{b['date']}（低点 ${b['low']:.2f}）"
            for b in state["paper_l3"]
            if not b.get("low_breached")
        ]
        window = [e["date"] for e in state["level2_events"] if e["status"] == "active"]
        lines.append(
            f"- {label}逐日回放。ARMED={state['armed']}，内部级别 {state['current_level']}，"
            f"待查 L2 {len(window)} 笔"
            + ("（" + "、".join(window) + "）" if window else "")
            + f"，未平模拟仓 {sum(b['status'] == 'open' for b in state['paper_l3'])} 笔。"
            + "历史模拟中尚在跟踪信号日低点的 L3 为"
            + ("、".join(watches) or "无")
            + "。"
        )
    lines += [
        "",
        ("切换迁移只更新 ARMED、内部级别、波段去重和内部 L2 检查。"
        "2026-12-09 收盘的实盘账本中，待查 L2、未平模拟仓、L3 低点检查和待确认盘中预判均为 0。迁移保留真实投递和仓位记录。历史邮件补发数为 0。"),
        "",
        "## 规则与复现",
        "",
        ("方案 a 在连续第 20 个交易日仍无两项 O、或收盘 < SMA50 时，于判定 T 前退出 ARMED。"
        "方案 d 的 T6 保留 20 日新高与 RSI 背离，并要求严格突破截至前一日已确认、距发生日至多 60 个交易日的最近波段高点。"
        "方案 e 的 T7 以截至上一日已确认的最近波段高点为参照，最高价严格突破且收盘 < 参照价 × 0.98，无年龄上限。"
        "按当前阈值，T4 的至少 7% 跌幅让距高点 <5% 的入口无法成立，因此仅在 ARMED 下触发。"),
        "",
        ("日线从 2018-12-07 预热。计算采用上一轮的 [OHLCV 快照](../l2_diagnostics/prices.csv.gz)、"
        "[顶部清单](../l2_diagnostics/peaks.csv)和[冻结的模拟仓模型](../trained_paths.json)。"
        "原规则逐日 L2 日期和 T 代码须与[上轮事件表](../l2_diagnostics/events.csv)完全一致。"),
        "",
        "在仓库根目录运行 `python -m mrna_monitor.l2_combined` 可重新生成报告。",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--migrate-state", type=Path, help="通过三项检查后静默迁移指定 state.json"
    )
    args = parser.parse_args()
    config = load_config()
    frame = add_path_features(prepare(FROZEN / "prices.csv.gz", config), config)
    frame = frame.loc[config["backtest"]["study"]["train_start"] :]
    periods = ranges(config, frame.index[-1])
    future = outcomes(frame, periods)
    peaks = pd.read_csv(FROZEN / "peaks.csv").query("scenario == 'base' and main")
    original, original_state = replay(frame, baseline_config(config))
    archived = pd.read_csv(FROZEN / "events.csv").query("scenario == 'base'")
    if original["L2"] != {r.date: r.codes.split("+") for r in archived.itertuples()}:
        raise ValueError("原规则与冻结 L2 记录不一致")
    combined, combined_state = replay(frame, config)
    traces = (original, combined)
    metrics = [
        statistics(
            frame, t, periods, future, peaks, config["backtest"]["study"]["cluster_gap"]
        )
        for t in traces
    ]
    flags = gate(*metrics, original["已记录L3"], combined["已记录L3"])
    write_report(
        metrics,
        traces,
        (original_state, combined_state),
        flags,
        differences(*traces),
        frame,
    )
    if args.migrate_state:
        if not all(flags):
            raise ValueError("上线标准未全部满足")
        live = load_state(args.migrate_state)
        migrated = migrate_internal(
            live, combined_state, frame.index[0].date().isoformat()
        )
        if migrated != live:
            save_state(args.migrate_state, migrated)


if __name__ == "__main__":
    main()
