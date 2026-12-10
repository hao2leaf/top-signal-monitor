"""Run the offline MRNA L2 audit from the repository root."""

import argparse
import gzip
import hashlib
from pathlib import Path

import pandas as pd

from .config import load_config
from .l2_diagnostic import SCENARIOS, baseline_config, prepare, ranges, run_replays
from .l2_diagnostic_stats import (
    cluster_marks,
    comparisons,
    group_statistics,
    outcomes,
    peak_catalog,
    peak_matches,
    random_reference,
)

DEST = Path("reports/l2_diagnostics")


def export(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.8g",
    )


def compute(prices, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    cfg = baseline_config(cfg)
    frame = prepare(prices, cfg)
    periods = ranges(cfg, frame.index[-1])
    study = cfg["backtest"]["study"]
    daily = outcomes(frame, periods)
    events = cluster_marks(run_replays(frame, cfg), frame.index, study["cluster_gap"])
    events = events.join(daily.drop(columns="trend"), on="date", validate="many_to_one")
    events["split"] = events.split.fillna("过渡")
    groups = group_statistics(events, periods)
    peaks = peak_matches(frame, events, peak_catalog(frame, periods))
    comparison = comparisons(events, peaks, frame.index, periods)
    bench, strata, matched_groups = [], [], []
    for i, split in enumerate(periods):
        pool = daily[daily.split == split]
        base = events[(events.scenario == "base") & (events.split == split)]
        for j, (unit, sample) in enumerate(
            (("事件", base), ("簇首", base.loc[base["head"]]))
        ):
            records, cells = random_reference(
                pool, sample, study["simulations"], [study["seed"], i, j]
            )
            bench.extend(dict(split=split, unit=unit, **r) for r in records)
            strata.extend(dict(split=split, unit=unit, **r) for r in cells)
            for axis, field in enumerate(("codes", "entry", "raw_codes")):
                for k, (label, subset) in enumerate(sample.groupby(field, sort=True)):
                    reference, _ = random_reference(
                        pool,
                        subset,
                        study["simulations"],
                        [study["seed"], i, j, axis + 1, k],
                    )
                    matched_groups.extend(
                        dict(split=split, unit=unit, group_by=field, label=label, **r)
                        for r in reference
                    )
    bench = pd.DataFrame(bench)
    for name, df in [
        ("events", events),
        ("groups", groups),
        ("peaks", peaks),
        ("scenarios", comparison),
        ("benchmark", bench),
        ("benchmark_groups", pd.DataFrame(matched_groups)),
        ("benchmark_strata", pd.DataFrame(strata)),
    ]:
        export(df, out / f"{name}.csv")
    blob = prices.read_bytes()
    digest = hashlib.sha256(
        gzip.decompress(blob) if prices.suffix == ".gz" else blob
    ).hexdigest()
    return frame, events, groups, peaks, comparison, bench, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=DEST / "prices.csv.gz")
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    data = compute(args.prices, load_config(args.config), args.output)
    write_report(*data, out=args.output)
    print(args.output / "README.md")


def md_table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        "",
    ]


def num(n, digits=2):
    return "—" if pd.isna(n) else f"{n:.{digits}f}"


def pct(p):
    return "—" if pd.isna(p) else f"{p:.1%}"


def day_text(day):
    return "—" if pd.isna(day) else str(pd.Timestamp(day).date())


def proportion(row, key):
    n = row[key + "_n"]
    if not n:
        return "—"
    return (
        f"{int(row[key + '_k'])}/{int(n)} · {pct(row[key])} "
        f"[{pct(row[key + '_lo'])}, {pct(row[key + '_hi'])}]"
    )


def pair(row, left, right):
    return f"{num(row[left])} / {num(row[right])}"


def group_rows(group):
    return [
        [
            r.label,
            r.events,
            proportion(r, "valid_high"),
            proportion(r, "valid_prior20"),
            pair(r, "fall10_avg", "rise10_avg"),
            pair(r, "fall20_avg", "rise20_avg"),
        ]
        for _, r in group.iterrows()
    ]


def date_list(value):
    return "无" if pd.isna(value) or value == "" else value.replace(",", "、")


def write_event_report(events, out):
    lines = [
        "# 现行 L2 逐日明细",
        "",
        (
            "每行对应一次实际可发的收盘提醒。"
            "触发当日记 ARMED 第 0 天。仅靠近高点入场的行没有 ARMED 起点。"
            "10 日口径的「是」表示未来十次收盘均没有严格超过相应参照价。幅度单位为信号日 ATR14。"
        ),
        "",
    ]

    def tag(value):
        return "—" if pd.isna(value) else "是" if value else "否"

    for split, sample in events[events.scenario == "base"].groupby("split", sort=False):
        lines += [f"## {split}", ""]
        lines += md_table(
            [
                "日期",
                "新代码",
                "收盘 $",
                "入口",
                "本轮 ARMED 日",
                "距 ARMED 交易日",
                "簇首日",
                "10日未失效（当日高 / 前20日高）",
                "10日跌/涨 ATR",
                "20日跌/涨 ATR",
            ],
            [
                [
                    day_text(r.date),
                    r.codes,
                    num(r.close),
                    r.entry,
                    day_text(r.armed_since),
                    num(r.age, 0),
                    day_text(r.cluster),
                    f"{tag(r.valid_high)} / {tag(r.valid_prior20)}",
                    f"{num(r.fall10)} / {num(r.rise10)}",
                    f"{num(r.fall20)} / {num(r.rise20)}",
                ]
                for r in sample.itertuples()
            ],
        )
    (out / "base_events.md").write_text("\n".join(lines), encoding="utf8")


def write_report(frame, events, groups, peaks, comparison, bench, digest, *, out):
    write_event_report(events, out)
    splits = ("训练", "验证")
    base = events[events.scenario == "base"]
    check = comparison[
        (comparison.scenario == "base") & comparison.unit.eq("事件")
    ].set_index("split")
    val = check.loc["验证"]
    controls = bench[(bench.split == "验证") & (bench.unit == "事件")].set_index(
        "metric"
    )
    lines = [
        "# MRNA 的 L2 预警诊断",
        "",
        (
            f"日线覆盖 {frame.index[0]:%Y-%m-%d} 至 **{frame.index[-1]:%Y-%m-%d}**，共 {len(frame):,} 个完整交易日。"
            f"训练期（2020–2022）有 **{int(check.loc['训练', 'events'])} 个 L2 提醒日**，"
            f"验证期（2024 年起）有 **{int(val.events)} 个**。2023 年只用于延续监测状态。"
        ),
        "",
        (
            f"验证期按现行失效线，10 日未失效为 **{proportion(val, 'valid_high')}**，"
            f"同年份、同 SMA200 趋势随机日的基准为 **{pct(controls.at['valid_high', 'reference'])}**。"
            f"换成信号前 20 日高点后，未失效为 **{proportion(val, 'valid_prior20')}**，"
            f"随机基准也变为 **{pct(controls.at['valid_prior20', 'reference'])}**。"
            f"10 日后股价确实收低的比例为 **{proportion(val, 'down10')}**。"
        ),
        "",
        "## A. 现行代码的四个答案",
        "",
        "1. ARMED 与内部级别没有定期到期清零。单笔 L2 超过 10 日只标记 expired。内部 L2 失效会重置状态，当天可以重新进入。",
        "2. T6 比较价格是否突破前 20 日最高价，同时比较 RSI 与最近已确认的波段高点 RSI。参照峰价格与参照峰年龄都没有额外限制。",
        "3. 仅近高点入口无法触发 T4。单日跌幅至少 7% 已意味着距 60 日高点至少 7%，不可能同时小于 5%。",
        "4. 281 美元来自配置。在线 O/T/C 没有另一条固定绝对股价，旧回测报告代码中另有 $105、$100 及指定月份，配置中还有生效日、监测起点与固定事件日。",
        "",
        "[代码原文、行号、所有固定参照及诊断口径](method.md)",
        "",
        "## B. 现行信号",
        "",
        "所有方括号为双侧 Wilson 95% 区间，随机分布的范围另有标记。10 日未失效统计观察的是未来收盘，方向胜率观察的是第 10 或第 20 日收盘是否低于信号收盘。",
        "",
    ]
    lines += md_table(
        [
            "区间",
            "计数单位",
            "数量",
            "当日高点未失效",
            "前20日高点未失效",
            "10日方向胜率",
            "20日方向胜率",
        ],
        [
            [
                r.split,
                r.unit,
                r.events,
                proportion(r, "valid_high"),
                proportion(r, "valid_prior20"),
                proportion(r, "down10"),
                proportion(r, "down20"),
            ]
            for _, r in comparison[comparison.scenario == "base"].iterrows()
        ],
    )
    lines += [
        "### T1–T8 单独及组合触发",
        "",
        (
            "下表按当日邮件会列出的新 T 代码互斥分组。跌/涨为自信号收盘至未来区间最低/最高的幅度，逐笔除以当日 ATR14 再取组内均值。"
            "零事件保留行，以免把未观察到误读为 0% 胜率。"
        ),
        "",
    ]
    hdr = [
        "分组",
        "事件数",
        "10日未失效（当日高）",
        "10日未失效（前20日高）",
        "10日跌 / 涨 ATR",
        "20日跌 / 涨 ATR",
    ]
    for split in splits:
        gr = groups[
            (groups.split == split)
            & (groups.unit == "事件")
            & (groups.basis == "新报代码")
        ]
        lines += [f"#### {split}", ""] + md_table(
            hdr, group_rows(gr[gr.kind.isin(["单项", "精确组合"])])
        )
    lines += [
        "[完整分组 CSV](groups.csv) 同时列出每个 T 参与组合、全部原始命中和簇首分组，并给出组内中位数、最极端一笔及观察数。",
        "",
        "### 按入口和簇首分组",
        "",
    ]
    selected = groups[(groups.kind == "入口") & (groups.basis == "新报代码")]
    lines += md_table(
        ["区间", "单位", *hdr],
        [
            [r.split, r.unit, *group_rows(pd.DataFrame([r]))[0]]
            for _, r in selected.iterrows()
        ],
    )
    total = groups[groups.kind == "总体"]
    lines += [
        "下面的峰谷回撤、谷峰涨幅按路径先后顺序计算，包含信号收盘作为路径起点。",
        "",
    ]
    lines += md_table(
        [
            "区间",
            "单位",
            "10日跌 / 涨（自信号收盘）",
            "10日回撤 / 上涨（沿路径）",
            "20日跌 / 涨（自信号收盘）",
            "20日回撤 / 上涨（沿路径）",
        ],
        [
            [
                r.split,
                r.unit,
                pair(r, "fall10_avg", "rise10_avg"),
                pair(r, "drawdown10_avg", "runup10_avg"),
                pair(r, "fall20_avg", "rise20_avg"),
                pair(r, "drawdown20_avg", "runup20_avg"),
            ]
            for _, r in total.iterrows()
        ],
    )
    lines += ["### 距进入 ARMED 的交易日数", ""]
    ages = []
    for split in splits:
        sub = base[base.split == split]
        a = sub.age.dropna()
        ages.append(
            [
                split,
                len(a),
                len(sub) - len(a),
                num(a.min(), 0),
                num(a.median(), 1),
                num(a.mean()),
                num(a.max(), 0),
            ]
        )
    lines += md_table(
        ["区间", "ARMED 入口数", "仅近高点数", "最短", "中位", "均值", "最长"], ages
    )
    lines += [
        "[逐次查看日期、ARMED 起点、年龄及后续波动](base_events.md)",
        "",
        "### 同年份、同趋势的随机基准",
        "",
        (
            "抽取 1,000 组与实际组等大的交易日。分层期望是按实际各层权重计算的精确均值。"
            "抽样范围为随机比例的中央 95%，第一抽的区间单独用 Wilson 计算。"
        ),
        "",
    ]
    b_rows = []
    for _, r in bench.iterrows():
        b_rows.append(
            [
                r.split,
                r.unit,
                "当日高" if r.metric == "valid_high" else "前20日高",
                proportion(r, "observed"),
                pct(r.reference),
                f"{pct(r.mc_lo)}–{pct(r.mc_hi)}",
                pct(r.percentile),
                f"{int(r.first_k)}/{int(r.first_n)} [{pct(r.first_lo)}, {pct(r.first_hi)}]",
            ]
        )
    lines += md_table(
        [
            "区间",
            "单位",
            "失效线",
            "实际未失效率",
            "分层期望",
            "随机比例中央95%",
            "实际所在分位",
            "固定第一抽 [Wilson 95%]",
        ],
        b_rows,
    )
    lines += [
        "[随机汇总](benchmark.csv) · [按 T 代码、精确组合和入口匹配的随机对照](benchmark_groups.csv) · [各年份、趋势的候选数、抽取数及 Wilson 区间](benchmark_strata.csv)",
        "",
        "## C. 单项方案对照",
        "",
        "各次只改变一条规则。方向胜按信号后第 10 日收低计。延迟以交易日计，负为提前、正为滞后。",
        "",
    ]
    for split in splits:
        comp = comparison[(comparison.split == split) & (comparison.unit == "事件")]
        lines += [f"### {split}", ""]
        lines += md_table(
            [
                "方案",
                "事件 / 簇",
                "10日方向胜率",
                "10日当日高未失效",
                "10日前20日高未失效",
                "命中顶部 / 总数",
                "首报平均延迟",
            ],
            [
                [
                    f"{r.scenario} {SCENARIOS[r.scenario]}",
                    f"{r.events} / {r.clusters}",
                    proportion(r, "down10"),
                    proportion(r, "valid_high"),
                    proportion(r, "valid_prior20"),
                    proportion(r, "peak_capture"),
                    num(r.mean_delay),
                ]
                for _, r in comp.iterrows()
            ],
        )
        lines += md_table(
            [
                "方案",
                "漏掉的全部顶部",
                "其中基线原能捕捉",
                "峰后首报均值（有报峰数）",
                "共同命中峰首报差（峰数）",
                "共同波段首报差（波段数）",
            ],
            [
                [
                    r.scenario,
                    date_list(r.missed),
                    date_list(r.newly_missed),
                    f"{num(r.post_mean)} ({int(r.post_n)})",
                    f"{num(r.paired_peak_shift)} ({int(r.paired_peak_n)})",
                    f"{num(r.wave_shift)} ({int(r.common_waves)})",
                ]
                for _, r in comp.iterrows()
            ],
        )
    lines += [
        "### 指定顶部的逐方案首报",
        "",
        "各单元格为峰前后各 10 日内的最早提醒及其交易日差。加号表示峰后，负号表示峰前。两个月合看只计一次，6 月高点另作复核。",
        "",
    ]
    anchor_rows = []
    for (dt, label), group in peaks[
        peaks.tag.str.contains("年") & ~peaks.tag.eq("2024年5月单列")
    ].groupby(["peak", "tag"], sort=True):
        samples = group.set_index("scenario")
        marks = []
        for name in SCENARIOS:
            row = samples.loc[name]
            marks.append(
                f"{day_text(row.alert)} ({int(row.delay):+d})"
                if pd.notna(row.alert)
                else "漏报"
            )
        anchor_rows.append([day_text(dt), num(group.iloc[0].high), label, *marks])
    lines += md_table(["峰日", "日内最高 $", "口径", *SCENARIOS], anchor_rows)
    lines += [
        "[全部顶部及窗口内所有 L2 日期](peaks.csv) · [六方案事件与簇首的全套指标](scenarios.csv)",
        "",
        "## 复现与字段",
        "",
        (
            f"评价用本地冻结 [日线快照](prices.csv.gz)，解压后 SHA-256 为 `{digest}`。"
            "现行规则与强制参考筛选两条对照逐日核对原生产函数。"
        ),
        "",
        "```powershell",
        "python -m mrna_monitor.l2_diagnostic_report",
        "```",
        "",
        "[完整判定和计分口径](method.md) · [所有方案逐笔 CSV](events.csv)",
        "",
        (
            "CSV 中 valid_high / valid_prior20 为两种未失效标签，down10 / down20 为到期收盘方向胜。"
            "fall / rise 从信号收盘量起，drawdown / runup 按路径先后计算。_n、_k 为有完整观察的分母及成功数，"
            "_lo、_hi 为 Wilson 区间。head 为簇首，age 为本轮 ARMED 的交易日数。过渡年不参与训练或验证统计。"
        ),
        "",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
