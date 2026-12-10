"""Render the five conclusions and supporting ledgers for the frozen A comparison."""

import pandas as pd

from .a_robustness import KEYS, SCOPES, contributions

NAMES = {
    "full": "全期",
    "train": "训练期",
    "oos": "样本外",
    "oos_ex_aug07": "样本外剔除 08-07",
}


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        "",
    ]


def usd(x, signed=False):
    return f"{x:+,.2f}" if signed else f"{x:,.2f}"


def pct(x):
    return "—" if pd.isna(x) else f"{x:.2%}"


def signed_pct(x):
    return "—" if pd.isna(x) else f"{x:+.2%}"


def close_to_zero(row):
    return row.ci95_low <= 0 <= row.ci95_high


def ranking(rows, field):
    return " > ".join(rows.sort_values(field, ascending=False)["strategy"])


def write_report(out, paired, metrics, boots, slip):
    keyed = metrics.set_index(["sample", "strategy"])
    base, a1 = (keyed.loc["full", s] for s in ("Baseline", "A1"))
    ob, o1, o2 = (keyed.loc["oos", s] for s in KEYS)
    stats = boots.set_index(["sample", "strategy", "statistic"])
    money_ci = stats.loc["full", "A1", "net_pnl_difference"]
    rate_ci = stats.loc["full", "A1", "total_roi_difference"]
    c = contributions(paired)
    concentrated = c["needed"] is not None and c["needed"] <= 2
    verdict = (
        "A1 与 Baseline 无显著差异"
        if close_to_zero(money_ci) or close_to_zero(rate_ci) or concentrated
        else "两项置信区间均在零的一侧"
    )
    one = slip[slip.slippage_multiple == 1]
    three = slip[slip.slippage_multiple == 3]
    columns = ("net_pnl_usd", "total_roi", "ex_aug07_roi")
    preserved = all(ranking(one, k) == ranking(three, k) for k in columns)
    relative = "高于" if a1.ex_aug07_roi > base.ex_aug07_roi else "未高于"
    pnl_relation = (
        "均低于" if max(o1.net_pnl_usd, o2.net_pnl_usd) < ob.net_pnl_usd else "分别对照"
    )
    roi_relation = (
        "均高于" if min(o1.total_roi, o2.total_roi) > ob.total_roi else "分别对照"
    )
    top = c["top"]
    coverage = sum(top) / c["total"] if c["total"] else float("nan")
    before = "、".join(top.index.strftime("%Y-%m-%d"))
    interval_text = (
        "两个区间均包含 0"
        if close_to_zero(money_ci) and close_to_zero(rate_ci)
        else "零点位置见区间"
    )
    dollar_order = ranking(three, "net_pnl_usd")
    excluded_order = ranking(three, "ex_aug07_roi")
    comparison_orders = (
        f"净盈亏及剔除 08-07 后收益率均为 {dollar_order}"
        if dollar_order == excluded_order
        else f"净盈亏为 {dollar_order}，剔除 08-07 后收益率为 {excluded_order}"
    )
    change_text = "三种排序均与 ×1 一致" if preserved else "部分排序相对 ×1 有变化"
    lines = [
        "# MRNA L3 · A1、A2 与 Baseline 的稳健性复核",
        "",
        f"1. **{verdict}。** 全期剔除 2026-08-07 后，A1 净赚 {usd(a1.ex_aug07_pnl_usd)} 美元、收益率 {pct(a1.ex_aug07_roi)}，{relative} Baseline 的 {usd(base.ex_aug07_pnl_usd)} 美元、{pct(base.ex_aug07_roi)}。",
        f"2. 样本外按净盈亏，A1、A2 分别为 {usd(o1.net_pnl_usd)}、{usd(o2.net_pnl_usd)} 美元，{pnl_relation} Baseline 的 {usd(ob.net_pnl_usd)} 美元。按投入收益率，A1、A2 为 {pct(o1.total_roi)}、{pct(o2.total_roi)}，{roi_relation} Baseline 的 {pct(ob.total_roi)}。",
        f"3. 全样本 A1−Baseline 的净盈亏差点估计 {usd(c['total'], True)} 美元，配对 95% 区间 [{usd(money_ci.ci95_low)}, {usd(money_ci.ci95_high)}] 美元。收益率差区间 [{rate_ci.ci95_low:.2f}, {rate_ci.ci95_high:.2f}] 个百分点。{interval_text}。",
        f"4. A1 的正差额集中在 {c['positive']} 个信号。差额绝对值最大的两个日期为 {before}，合计占总净差额 {pct(coverage)}。去掉两日后剩 {usd(c['remaining'])} 美元。",
        f"5. 滑点 ×3 时{change_text}。{comparison_orders}，全期投入收益率为 {ranking(three, 'total_roi')}。",
        "",
        "## 全期、训练期与样本外",
        "",
        "训练期为 2020-01-01 至 2022-12-31，样本外为 2023-01-01 至 2026-12-09。按 L3 收盘日归属整笔交易，跨界持仓的后续盈亏也归回该信号。2023–2025 年均无 L3 候选，样本外的 13 个候选和 7 次入场均在 2026 年。最后一组先去掉 2026-08-07，再在剩余样本中独立计算所有指标。",
        "",
    ]
    overview = []
    for sample in SCOPES:
        for strategy in KEYS:
            r = keyed.loc[sample, strategy]
            overview.append(
                [
                    NAMES[sample],
                    strategy,
                    usd(r.net_pnl_usd),
                    usd(r.capital_usd),
                    pct(r.total_roi),
                    usd(r.ex_aug07_pnl_usd) + " / " + pct(r.ex_aug07_roi),
                    usd(r.ex_top2_pnl_usd) + " / " + pct(r.ex_top2_roi),
                    pct(r.loo_min_roi) + " / " + (r.loo_removed_dates or "—"),
                    usd(r.realized_max_drawdown_usd)
                    + " / "
                    + usd(r.marked_max_drawdown_usd),
                    f"{int(r.entries)} / {int(r.adds)} / {int(r.contracts)}",
                    f"{int(r.wins)}/{int(r.settled_signals)} · {pct(r.win_rate)}",
                ]
            )
    lines += table(
        [
            "样本",
            "方案",
            "净盈亏 $",
            "累计投入 $",
            "投入收益率",
            "剔除 08-07 · 净盈亏 $ / 收益率",
            "剔除最赚两笔 · 净盈亏 $ / 收益率",
            "留一最低收益率 / 剔除日",
            "最大回撤 $ · 已实现 / 逐日盯市",
            "入场 / 补仓 / 合约",
            "已平信号胜率",
        ],
        overview,
    )
    lines += [
        "每次剔除都删除该信号的全部盈亏及投入，收益率取剩余总盈亏除以剩余总投入。各组“最赚两笔”按该方案、该分段的美元盈利排序。留一法逐一剔除组内每个候选。回撤从零起步对累计盈亏取峰谷差，已实现序列合并同一开盘平仓，盯市序列汇总持仓每日扣退出滑点的估值变化。分段和剔除复用原始成交，不改变其他信号的接纳与补仓。分段候选数、剔除后的成本及具体日期见明细。[分段指标 CSV](split_metrics.csv)",
        "",
        "## 20 个候选的逐信号差额",
        "",
        "入场与补仓栏均按 Baseline / A1 / A2 排列。净盈亏单位为美元，实际未入场的策略按零投入、零盈亏保留。",
        "",
    ]
    ledger = []
    for day, r in paired.iterrows():
        reasons = []
        entries = []
        adds = []
        for name in KEYS:
            k = name.lower()
            entered = r[k + "_entered"]
            added = r[k + "_added"]
            entries.append("是" if entered else "否")
            adds.append("是" if added else "否")
            if entered and not added:
                reason = r[k + "_add_reason"].removeprefix("取消：")
                reasons.append(f"{name} 补仓条件未满足（{reason}）")
            elif not entered:
                reasons.append(name + " " + r[k + "_entry_reason"])
        if (
            not any(r[k.lower() + "_entered"] for k in KEYS)
            and len({r[k.lower() + "_entry_reason"] for k in KEYS}) == 1
        ):
            reasons = ["三者" + r["baseline_entry_reason"]]
        ledger.append(
            [
                day.date(),
                NAMES[r["split"]],
                "/".join(entries),
                "/".join(adds),
                *[usd(r[k.lower() + "_pnl_usd"]) for k in KEYS],
                usd(r.a1_minus_baseline_usd, True),
                usd(r.a2_minus_baseline_usd, True),
                "、".join(reasons) or "—",
            ]
        )
    lines += table(
        [
            "L3 日期",
            "分段",
            "入场",
            "补仓",
            "Baseline $",
            "A1 $",
            "A2 $",
            "A1−Baseline $",
            "A2−Baseline $",
            "未成交原因",
        ],
        ledger,
    )
    lines += [
        f"**A1−Baseline** 合计 {usd(c['total'], True)} 美元，差额为正 {c['positive']} 个、负 {c['negative']} 个、零 {c['zero']} 个。",
        "",
    ]
    gross = paired["a1_minus_baseline_usd"].abs().sum()
    lines += table(
        [
            "绝对差额最大的信号",
            "带方向的差额 $",
            "占总净差额（带正负号）",
            "占所有绝对差额",
        ],
        [
            [
                d.date(),
                usd(x, True),
                signed_pct(x / c["total"]) if c["total"] else "—",
                pct(abs(x) / gross) if gross else "—",
            ]
            for d, x in top.items()
        ],
    )
    lines += [
        (
            f"占总净差额以 {usd(c['total'])} 美元为分母，正负贡献会抵消。剔除上述两日后总差额为 {usd(c['remaining'])} 美元。"
            "以剔除最少几个正贡献就能使总优势归零或转负衡量集中度，本次只需剔除 2021-02-23。该日 A1 的两张合约触发结构止损，较 Baseline 的到期退出少亏。2026-07-17 的 A1 首仓触发结构止损且取消补仓，当笔较 Baseline 多亏。[逐信号 CSV，含各笔投入、原因及留一结果](per_signal_diff.csv)"
        ),
        "",
        "## 配对 bootstrap",
        "",
        "每轮等概率、有放回抽取与原样本相同数量的候选日期，同一日期的三套方案共同抽入。全样本与样本外各自以种子 20261210 初始化 NumPy PCG64，分别抽取 10,000 轮。每次先加总抽中信号的投入及盈亏，再计算两套投入收益率相差多少个百分点。",
        "",
    ]
    data = []
    for r in boots.itertuples():
        unit = "美元" if r.unit == "USD" else "个百分点"
        data.append(
            [
                NAMES[r.sample],
                r.strategy + "−Baseline",
                unit,
                usd(r.point_estimate, True),
                usd(r.bootstrap_mean, True),
                f"[{usd(r.ci95_low)}, {usd(r.ci95_high)}]",
                pct(r.p_gt_zero),
                f"{r.valid_draws:,} / {r.resamples:,}",
            ]
        )
    lines += table(
        [
            "样本",
            "配对差额",
            "单位",
            "点估计",
            "重抽样均值",
            "95% 百分位区间",
            "P(差额 > 0)",
            "有效 / 总轮数",
        ],
        data,
    )
    lines += [
        (
            f"全样本 {int(base.candidates)} 个候选、样本外 {int(ob.candidates)} 个候选，包含冷却期跳过的零金额行。"
            f"样本外有 {int(stats.loc[('oos', 'A1', 'total_roi_difference'), 'zero_capital_draws_excluded'])} 轮抽中信号的总投入为零，该轮美元差额仍有效，收益率差无定义。"
            "零差额计入分母，正差额的概率只计严格大于零的抽样。金额在舍入前加总，仅将机器精度残差视为零。区间取第 2.5 和第 97.5 百分位，独立抽样单位为候选日期，同簇日期可能相关。P(差额 > 0) 是抽样占比。样本外沿用已选参数，此段历史已在先前报告中使用。[Bootstrap 明细](bootstrap_results.csv)"
        ),
        "",
        "## 滑点敏感性",
        "",
        "×k 将每股滑点改为 max(权利金 × 5% × k, $0.10 × k)，逐次重算开仓支出、收盘净收益触发和下一开盘平仓。Baseline 沿用原报告的卖出回收零下限，A1、A2 沿用原变体的全额扣费。",
        "",
    ]
    lines += table(
        [
            "滑点",
            "方案",
            "全期净盈亏 $",
            "全期收益率",
            "剔除 08-07 净盈亏 $",
            "剔除后收益率",
        ],
        [
            [
                f"×{r.slippage_multiple}",
                r.strategy,
                usd(r.net_pnl_usd),
                pct(r.total_roi),
                usd(r.ex_aug07_pnl_usd),
                pct(r.ex_aug07_roi),
            ]
            for r in slip.itertuples()
        ],
    )
    lines += [
        "[滑点明细及各口径排名](slippage_sensitivity.csv)",
        "",
        "三套方案均用原 20 个收盘候选、同一份 MRNA 日线和 IV×1.2 的 Black–Scholes 模型。A1、A2 的结构线均冻结在信号日收盘 − 1.5×ATR14。A2 另要求补仓前一日收盘 ≥ SMA20。×1 已逐张对照归档开平仓日期、原因、行权价、成本和盈亏。变体配置默认关闭。运行 `python -m mrna_monitor.a_robustness` 可离线复现。[上轮选定参数](variants/selection.csv) · [冻结候选](l2_combined/l3_calls/l3_timed_signals.csv) · [行情快照](l2_diagnostics/prices.csv.gz)",
        "",
    ]
    (out / "a_vs_baseline_robustness.md").write_text("\n".join(lines), encoding="utf8")
