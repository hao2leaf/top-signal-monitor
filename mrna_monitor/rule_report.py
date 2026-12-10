"""Render the MRNA rule study directly from the frozen daily, signal and portfolio ledgers."""

from pathlib import Path

import pandas as pd

from .rule_metrics import HORIZONS
from .rule_trace import REASONS, WINDOWS


def fmt(value, spec=".2f"):
    return "—" if pd.isna(value) else format(value, spec)


def pct(value):
    return fmt(value, ".2%")


def usd(value):
    return fmt(value, ",.2f")


def day(value):
    return pd.Timestamp(value).date().isoformat()


def md_table(headers, records):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(cell).replace("|", "／") for cell in record) + " |"
        for record in records
    )
    return "\n".join(lines)


def source(file, needle, title):
    path = Path(__file__).parent / file
    pos = next(
        i
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if needle in line
    )
    return f"[{title}](../../mrna_monitor/{file}#L{pos})"


def range_review(trace, l2):
    statuses = {
        "invalidated": "已失效",
        "expired": "检查期结束",
        "active": "观察中",
        "": "无",
    }
    price_rows, day_rows, event_rows = [], [], []
    for name, (start, end) in WINDOWS.items():
        t = trace.loc[start:end]
        peak, trough = t.high.idxmax(), t.low.idxmin()
        # Require the peak to have occurred on a previous session.
        pairs = t.low / t.high.cummax().shift(1) - 1
        pullback_low = pairs.idxmin()
        pullback_high = t.loc[t.index < pullback_low, "high"].idxmax()
        price_rows.append(
            [
                name,
                f"{day(peak)} / {t.at[peak, 'high']:.2f}",
                f"{day(trough)} / {t.at[trough, 'low']:.2f}",
                f"{day(pullback_high)} → {day(pullback_low)}",
                pct(pairs.min()),
                f"{int(t.candidate.sum())} / {int(t.paper_recorded.sum())}",
            ]
        )
        days = dict.fromkeys((peak, trough, pullback_high, pullback_low))
        if name == "2026年1月中旬":
            days.update(
                dict.fromkeys(
                    pd.Timestamp(d) for d in ("2026-01-20", "2026-01-22", "2026-01-23")
                )
            )
        for d in sorted(days):
            row = t.loc[d]
            latest = statuses[row.last_l2_status_asof]
            if row.last_l2_invalidated_asof:
                latest += " " + row.last_l2_invalidated_asof
            day_rows.append(
                [
                    name,
                    day(d),
                    f"{row.close:.2f}",
                    f"{row.level_before_l3} / {row.end_level}",
                    pct(row.drawdown60),
                    "/".join("1" if row[c] else "0" for c in ("C1", "C2", "C3")),
                    row.unused_c or "—",
                    f"{row.last_l2_date} {latest}",
                    row.first_blocker,
                ]
            )
        events = l2[
            l2.date.dt.strftime("%Y-%m-%d").between(start, end)
            | l2.invalidated_date.astype(str).between(start, end)
        ]
        history = [
            f"{day(e.date)} → {e.invalidated_date}"
            if e.invalidated_date
            else f"{day(e.date)}（{statuses[e.status]}）"
            for e in events.itertuples()
        ]
        candidates = [
            f"{day(d)} {r.candidate_codes}（{'价差已记录' if r.paper_recorded else r.first_blocker}）"
            for d, r in t[t.candidate].iterrows()
        ]
        event_rows.append(
            [name, "、".join(history) or "无", "、".join(candidates) or "无"]
        )
    return [
        "## 七个看图窗口",
        "区间最高和最低独立搜索。另列区间内先出现盘中高点、至少下一交易日才出现低点的最大跌幅。逐日状态表使用当天收盘可知的最近 L2。下表的 L2 失效日另按完整回放汇总。",
        md_table(
            [
                "窗口",
                "最高日 / 价",
                "最低日 / 价",
                "最大回落的高点日 → 低点日",
                "高到低",
                "候选 / 价差记录",
            ],
            price_rows,
        ),
        md_table(
            [
                "窗口",
                "关键日",
                "收盘 $",
                "判 L3 前 / 收盘级别",
                "距60日高",
                "原始 C1/C2/C3",
                "未用 C",
                "当时最近 L2 及状态",
                "首个阻断或结果",
            ],
            day_rows,
        ),
        "2026 年 1 月 20 日收盘为 43.00 美元，随后 22 日盘中到过 55.20 美元，23 日最低 46.84 美元。图上约 43 至 47 的两点之间包含一段上涨。",
        md_table(
            [
                "窗口",
                "窗口内触发或失效的 L2，箭头右侧为失效日",
                "窗口内全部 L3 候选及线上门槛",
            ],
            event_rows,
        ),
    ]


def l2_section(l2):
    rows = []
    for group, sample in [
        ("全期", l2),
        ("训练", l2[l2.split == "train"]),
        ("样本外", l2[l2.split == "oos"]),
    ]:
        for strength in ("强", "弱"):
            a = sample[sample.strength == strength]

            def stats(h, sample=a):
                r = sample[f"ret{h}"].dropna()
                return " / ".join(
                    [str(len(r)), pct(r.mean()), pct(r.median()), pct((r > 0).mean())]
                )

            rows.append(
                [
                    group,
                    strength,
                    len(a),
                    stats(10),
                    stats(20),
                    f"{int(a.invalidated.count())} / {pct(a.invalidated.mean())}",
                    f"{int(a.take_profit_hit.count())} / {pct(a.take_profit_hit.mean())}",
                ]
            )
    return [
        "## L2 的止盈信号命中率",
        "强 L2 当天已处于 ARMED（含当日新进入）；弱 L2 仅经距离 60 日高点不足 5% 的入口。两项参考筛选分别为涨幅条件和距离 52 周高点条件。止盈命中定义为接下来 20 个交易日的最高价不超过信号日最高价的 1.05 倍。失效率、涨跌和命中率分别用已有完整观察的事件作分母。",
        md_table(
            [
                "分段",
                "L2",
                "事件",
                "10日 n / 均值 / 中位 / 上涨率",
                "20日 n / 均值 / 中位 / 上涨率",
                "可判失效 n / 失效率",
                "可判止盈 n / 命中率",
            ],
            rows,
        ),
        f"全部 {len(l2)} 笔的 T 代码、ARMED、两项筛选、信号价、失效日、5/10/20 日收益与 20 日内最大涨跌列在 [L2 事件表](l2_events.csv)。",
    ]


def matrix_section(summary, selection):
    parent, delayed, winner = selection
    idx = summary.set_index(["variant", "scope", "exclude_gap_cluster"])
    names = summary.variant.drop_duplicates()
    scores, outcomes, splits = [], [], []
    for label in names:
        train = idx.loc[label, "train", False]
        out = idx.loc[label, "oos", False]
        clean = idx.loc[label, "oos", True]
        all_ = idx.loc[label, "full", False]
        ex = idx.loc[label, "full", True]
        scores.append(
            [
                label,
                f"{int(train.candidates)} / {int(out.candidates)}",
                f"{int(train.entries)} / {int(out.entries)}",
                f"{int(train.paper_records)} / {int(out.paper_records)}",
                fmt(train.timing_score),
                fmt(out.timing_score),
                fmt(clean.timing_score),
            ]
        )

        def result(r):
            return [
                f"{int(r.entries)} / {int(r.settled)}",
                usd(r.net_pnl),
                pct(r.roi),
                usd(r.marked_max_dd),
                pct(r.win_rate),
            ]

        outcomes.append([label, *result(all_), *result(ex)])
        splits.append(
            [
                label,
                usd(train.net_pnl),
                pct(train.roi),
                usd(out.net_pnl),
                pct(out.roi),
                usd(clean.net_pnl),
                pct(clean.roi),
            ]
        )
    top = idx.loc[winner, "full", False]
    base = idx.loc["Baseline", "full", False]
    b_ex = idx.loc["Baseline", "full", True]
    w_ex = idx.loc[winner, "full", True]
    return [
        "## 所有消融与组合",
        "训练为 2020-01-01 至 2022-12-31，样本外为 2023-01-01 至 2026-12-09。下表每对数字依次为训练、样本外。候选按原始收盘信号日期归段，成交时间按实际开盘。择时列为相对同期随机组的综合百分位。",
        md_table(
            [
                "规则",
                "候选 训 / 外",
                "单腿入场 训 / 外",
                "线上价差记录 训 / 外",
                "训练择时",
                "样本外择时",
                "样本外去跳空簇择时",
            ],
            scores,
        ),
        f"V2 与现行一致，C1 的实际开关等同 V1。组合名称中的 C1–C4 表示实验组合，信号代码列中的 C1–C4 表示 K 线条件。C4 的信号母方案由训练期选为 {parent}。确认方式选为 {delayed}，它与叠加 V6 的结果均已列出；最终训练选择为 {winner}。同分时先选开关少者，再按预先列出的顺序。",
        "### 单腿 call 全期和剔除跳空整簇的盈亏",
        "每行前五个数值为全期，后五个为剔除整簇后。盈亏与逐日盯市最大回撤均为美元。胜率按已结清的首仓加补仓一组计算。未结清仓位另按截至日可变现值列入净盈亏和回撤。",
        md_table(
            [
                "规则",
                "入场 / 结清",
                "净盈亏",
                "投入收益率",
                "最大回撤",
                "胜率",
                "去簇入场 / 结清",
                "去簇净盈亏",
                "去簇收益率",
                "去簇回撤",
                "去簇胜率",
            ],
            outcomes,
        ),
        f"Baseline 累计投入 {usd(base.capital)} 美元，选中方案投入 {usd(top.capital)} 美元。剔除整簇后，二者投入分别为 {usd(b_ex.capital)} 和 {usd(w_ex.capital)} 美元，每次均以剩余投入重算收益率。",
        "<details><summary>训练期和样本外的期权净盈亏与投入收益率</summary>\n\n"
        + md_table(
            [
                "规则",
                "训练净盈亏",
                "训练收益率",
                "样本外净盈亏",
                "样本外收益率",
                "样本外去簇净盈亏",
                "样本外去簇收益率",
            ],
            splits,
        )
        + "\n\n</details>",
    ]


def details_section(summary, signals, winner):
    detail = []
    for x in summary[
        (~summary.exclude_gap_cluster)
        & summary.variant.isin(["Baseline", winner])
        & summary.scope.isin(["train", "oos"])
    ].itertuples():
        for h in HORIZONS:

            def val(k, item=x, horizon=h):
                return getattr(item, k + str(horizon))

            detail.append(
                [
                    x.variant,
                    "训练" if x.scope == "train" else "样本外",
                    h,
                    val("n"),
                    pct(val("mean")),
                    pct(val("median")),
                    pct(val("up")),
                    " / ".join(
                        fmt(val("pct_" + k), ".1f") for k in ("mean", "median", "up")
                    ),
                    f"{fmt(val('mae_atr_mean'))} / {fmt(val('mae_atr_median'))}",
                    pct(x.bias_mean),
                ]
            )
    result = [
        "## 入场后正股走势与单笔盈亏",
        "负向波动按入场日至第 h 日的最低价相对入场开盘价计算，以入场前收盘时的 ATR14 标准化，最低为零。局部低点偏离 = 入场开盘价 ÷ 前后各 10 个交易日（含当日）内最低收盘价 − 1，允许负值。偏离和不利波动越小表示入场越靠近低点。",
        md_table(
            [
                "规则",
                "分段",
                "交易日",
                "成熟样本",
                "平均涨跌",
                "中位涨跌",
                "上涨率",
                "三者随机百分位",
                "MAE 均值 / 中位 ATR",
                "局部低点偏离均值",
            ],
            detail,
        ),
    ]
    distribution = []
    for r in summary[summary.scope.eq("full")].itertuples():
        distribution.append(
            [
                r.variant,
                "去跳空簇" if r.exclude_gap_cluster else "全期",
                int(r.settled),
                *[
                    usd(getattr(r, k))
                    for k in ("pnl_min", "pnl_p25", "pnl_median", "pnl_p75", "pnl_max")
                ],
            ]
        )
    result.append(
        "<details><summary>全部方案的单笔盈亏分布，单位美元</summary>\n\n"
        + md_table(
            ["规则", "范围", "已结清", "最小", "25%", "中位", "75%", "最大"],
            distribution,
        )
        + "\n\n</details>"
    )
    result.append(
        "每种规则、分段、剔除口径、持有期的样本数、涨幅均值/中位数、上涨率、各自随机百分位、MAE 和局部低点偏离均在 [方案汇总表](variant_summary.csv)。每个信号的两腿合计盈亏、投入、补仓日、平仓日、入场或被拦原因在 [逐信号表](variant_signals.csv)。"
    )
    result.append("## 相对 Baseline 新增和消失的 L3")
    rows = []
    signature = {}
    for label, group in signals.groupby("variant", sort=False):
        changed = group[
            group.candidate_change.isin(["新增", "消失", "代码变化"])
        ].copy()
        key = tuple(
            (
                day(x.signal),
                x.candidate_change,
                x.baseline_codes if pd.notna(x.baseline_codes) else "",
                x.codes if pd.notna(x.codes) else "",
                x.signal_close,
                x.forward20_from_signal if pd.notna(x.forward20_from_signal) else None,
            )
            for x in changed.itertuples()
        )
        signature.setdefault(key, []).append(label)
        counts = group.candidate_change.value_counts()
        rows.append(
            [
                label,
                counts.get("新增", 0),
                counts.get("消失", 0),
                counts.get("代码变化", 0),
                *(
                    int((group.entry_change == s).sum())
                    for s in ("新增", "消失", "移期")
                ),
                *(
                    int((group.paper_change == s).sum())
                    for s in ("新增", "消失", "移期")
                ),
            ]
        )
    result.append(
        md_table(
            [
                "规则",
                "候选新增",
                "候选消失",
                "代码变化",
                "成交新增",
                "成交消失",
                "成交移期",
                "价差新增",
                "价差消失",
                "价差移期",
            ],
            rows,
        )
    )
    result.append(
        "以下按完全相同的候选差异合并列名。收盘价取原始候选日，之后 20 日涨跌从该日收盘计算。延迟确认只改变成交的情况在上表及 CSV 的 entry_change、decision_date、entry 中标出。"
    )
    for key, labels in signature.items():
        if not key:
            result.append("候选日期和代码完全一致：" + "、".join(labels) + "。")
        else:
            rows = [
                [d, status, fmt(c), old or "—", new or "—", pct(ret)]
                for d, status, old, new, c, ret in key
            ]
            result.append(
                "<details><summary>"
                + "、".join(labels)
                + "</summary>\n\n"
                + md_table(
                    ["信号日期", "变化", "收盘 $", "原代码", "现代码", "随后20日涨跌"],
                    rows,
                )
                + "\n\n</details>"
            )
    return result


def write_report(out, study, trace, l2, signals, summary, selection):
    winner = selection[-1]
    table = summary.set_index(["variant", "scope", "exclude_gap_cluster"])
    b = table.loc["Baseline", "full", False]
    w = table.loc[winner, "full", False]
    btrain = table.loc["Baseline", "train", False]
    bout = table.loc["Baseline", "oos", False]
    tr = table.loc[winner, "train", False]
    oo = table.loc[winner, "oos", False]
    ex = table.loc[winner, "full", True]
    base_ex = table.loc["Baseline", "full", True]
    pool = trace[trace.universe]
    blocked = pool[pool.first_blocker == "内部级别不足"]
    sole = pool[pool.sole_blocker == "内部级别不足"]
    single = [x for x in summary.variant.drop_duplicates() if x.startswith("V")]
    added = [
        x
        for x in single
        if table.loc[x, "full", False].entries > b.entries
        and table.loc[x, "train", False].timing_score <= btrain.timing_score
        and table.loc[x, "oos", False].timing_score <= bout.timing_score
    ]
    also = [
        x
        for x in single
        if table.loc[x, "train", False].timing_score > btrain.timing_score
        and table.loc[x, "oos", False].timing_score > bout.timing_score
    ]
    notes = [
        "# MRNA 的 L2/L3 诊断与入场回测",
        "\n".join(
            [
                f"1. 首要阻断是内部级别不足。在 {len(pool)} 个调查日中，它首先阻断 {len(blocked)} 天（{blocked.swing_id.nunique()} 个波段），单独阻断 {len(sole)} 天（{sole.swing_id.nunique()} 个波段）。",
                f"2. 训练和样本外择时百分位都提高的单项是 {'、'.join(also) or '无'}。{winner} 相对 Baseline 的训练值为 {tr.timing_score:.2f} 对 {btrain.timing_score:.2f}，样本外为 {oo.timing_score:.2f} 对 {bout.timing_score:.2f}。",
                f"3. {'、'.join(added) or '无单项'} 增加全期单腿入场次数，但训练和样本外的综合择时百分位都没有提高。",
                f"4. 训练选择 {winner} 作为研究配置。剔除 8 月跳空整簇后，单腿 call 净赚 {usd(ex.net_pnl)} 美元，Baseline 净赚 {usd(base_ex.net_pnl)} 美元，线上继续用 Baseline。",
                f"5. {winner} 的训练 / 样本外只有 {int(tr.entries)} / {int(oo.entries)} 次入场，共 {int(w.settled)} 笔已结清。小样本、重叠持有窗口和一个跳空簇限制了结论。",
            ]
        ),
        "## Baseline 规则核对",
        "内部 L2 在其后第 1–10 个交易日，首次收盘严格高于信号日最高价即失效。失效日先将内部级别清零、关闭 ARMED，清空 armed_since、armed_signals，移除 armed_last_hot；保留 fired_signals、internal_fired_l2、失效历史及模拟仓。若当天又有独立新信号，可重新进入相应级别。第 10 天未失效后仅结束该笔检查（第 11 天标 expired）。以后除其他内部 L2 失效外，级别没有独立降级计时。ARMED 的冷却或跌破 SMA50 只结束 ARMED。 "
        + source("state.py", "def _check_invalidations", "失效检查与重置")
        + " · "
        + source("state.py", "if would_arm:", "ARMED 状态更新")
        + "。",
        "C1 为连续两日收在 SMA20 下方，C2 为更低的已确认波段高点形成后收破参考波段低点，C3 为该周最后一个交易日收盘低于十周线。判定顺序为①内部级别 ≥ 2、②距 60 日高点回撤 ≥ 15%、③收盘 > SMA200（当前斜率开关关闭）、④有当前波段尚未使用的 C 代码。前③项通过后才记已用，线上价差准入在写入之后，因此候选有可能消耗代码但未开仓。V2 已由现行规则实现。 "
        + source("signals.py", "def confirmation_signals", "C1–C3")
        + " · "
        + source("state.py", "qualified = int", "L3 顺序")
        + " · "
        + source("state.py", "def _new_signals", "代码去重")
        + " · "
        + source("paper.py", "def prepare_entry", "价差准入")
        + "。",
        "波段由最近确认的波段高点原始日期标识。右侧第 5 根 K 线收盘时才公布新波段；每个代码可在新波段再用一次。L2 失效沿用当前波段。另一种分组是 L3 候选簇，相邻候选相距 ≤10 个交易日即连在同簇。60 日高点取含当日的 60 根日线 High 最大值，回撤为（60 日最高价 − 当日收盘）/ 60 日最高价。 "
        + source("indicators.py", 'result[f"high{period}"]', "60 日最高价")
        + " · "
        + source("indicators.py", "confirmation_idx = pivot_idx", "右侧确认")
        + " · "
        + source("indicators.py", 'result["swing_id"] = result["confirmed', "波段切换")
        + "。",
        "## 每日阻断归因",
        f"共回放 {len(trace):,} 个收盘。下表限定为收盘 > SMA200 且距 60 日高点回撤 ≥ 8% 的 {len(pool)} 天。首项按①→④→线上价差门槛排序；唯一项指当天其他门槛全通。波段数为该行涉及的不同 swing_id 数，跨行可能重叠。价差的同日记录、同簇未平和构建可行性对每天都独立检查，同时保留是否真正走到该步。",
    ]
    counts = []
    for reason in (*REASONS, "已记录"):
        first = pool[pool.first_blocker == reason]
        only = pool[pool.sole_blocker == reason]
        any_ = pool[
            pool.all_blockers.str.split("+", regex=False).map(
                lambda failures, item=reason: item in failures
            )
        ]
        counts.append(
            [
                reason,
                len(first),
                first.swing_id.nunique(),
                len(only),
                only.swing_id.nunique(),
                len(any_) if reason != "已记录" else "—",
            ]
        )
    notes.append(
        md_table(
            ["原因", "首项天数", "首项波段", "唯一天数", "唯一波段", "含重叠的阻断日"],
            counts,
        )
    )
    notes.append(
        f"Baseline 共有 {int(b.candidates)} 个独立日期的公式候选，线上价差记录 {int(b.paper_records)} 个。单腿 call 独立执行，{int(b.entries)} 次入场、{int(b.contracts)} 张合约，净盈亏 {usd(b.net_pnl)} 美元，收益率 {pct(b.roi)}。候选日期、代码及每张期权的开平仓日、行权价、滑点、盈亏均与冻结档案核对。[逐交易日阻断记录](blocker_attribution.csv)"
    )
    notes.extend(range_review(trace, l2))
    notes.extend(l2_section(l2))
    notes.extend(matrix_section(summary, selection))
    notes.extend(details_section(summary, signals, winner))
    vol = study.market.frame.at[study.shock, "Volume"]
    anchor = "、".join(day(v) for v in sorted(study.anchor_dates))
    notes += [
        "## 计算口径与复算",
        (
            f"- 固定行情取自 [MRNA 日线快照](../l2_diagnostics/prices.csv.gz)，截至 2026-12-09。指标的热身数据始于 {day(study.market.frame.index[0])}，2020 年第一个交易日以空的信号和持仓状态开始。Baseline 候选与 [已归档的信号](../l2_combined/l3_calls/l3_timed_signals.csv)、合约与 [原单腿账本](../l2_combined/l3_calls/l3_timed_legs.csv) 逐一对齐。\n"
            "- V1 资格自强、弱任一新的内部 L2 起生效，可由下一笔续期。40 或 60 个交易日含赋予当日，收盘严格低于 SMA200 即清除。V3 回撤下限为 max(floor, k × ATR14 / 收盘)。V4 比较当日 SMA20 与 10 个交易日前的值，近三日的每根最低价与该日自己的 SMA20 + 0.5 × ATR14 比较，另验当日收盘 > SMA50 且 > SMA10。C4 波段去重沿用现行账本。\n"
            "- V5 从原候选后的第 1–5 个收盘等确认，次日开盘执行。作废线固定为原候选日低点 − 当日 ATR14，作废优先。到第 5 日未确认，a 作废、b 安排次日开盘；截至日尚未走满则维持等待。候选日仍受原冷却约束。V6 的额外一笔要求原候选收盘较同簇首次实际入场价低至少 1.5 个候选日 ATR14，保留首笔，各信号仍用原定补仓。每簇至多两笔首仓。冷却结束时同簇仍有持仓也须满足该跌幅；无同簇持仓时按原规则轮换。V7 仅标注强弱。\n"
            "- 单腿使用 Black–Scholes，实际波动率为 20 日年化值 × 1.2。开盘估值使用前一收盘的波动率，滑点每边每股 max(权利金 × 5%, $0.10)。首仓和补仓均为各自开盘价的 1.03 倍行权价，到期仍以原信号日为锚，补仓以实际首仓日加 7 个自然日安排。未满 14 天净赚超过 150% 才安排次日开盘卖，满 14 天首个净盈利收盘安排卖出，最迟到期日开盘平仓。股价门槛、线上价差的构建与出场模型沿用原配置。\n"
            "- 择时收益从实际入场开盘至第 5/10/20/40 个后续交易日收盘计算。每个指标仅用在该分段截止前已走完的样本。随机抽前一收盘满足调查门槛的次日开盘，分段匹配、样本数按指标匹配；每组内无放回抽日期，重复 10,000 次，种子 20261210。综合分是四个期限的均值、中位数、上涨率共 12 个随机百分位的等权平均。只用训练综合分选择，期权盈亏、样本外和前后 10 日低点均用于评价。\n"
            f"- 最大 8 月跳空在 {day(study.shock)}，前收至开盘 {pct(study.shock_gap)}，成交量 {int(vol):,} 股。Baseline 对应整簇含 {anchor}。每一方案剔除持仓跨过该次开盘的信号所在整簇，也剔除与这批 Baseline 候选日期相交的整簇；保留其余原成交，不重新分配被释放的资金。随机对照仍来自同一调查日池，按剔除后样本数重新匹配。各方案删除的簇首日见 removed_cluster_ids。\n"
            "- 最大回撤为合并全部实际持仓每日盯市净盈亏曲线的峰谷差，包含同时持仓。已实现部分单列 realized_pnl，截止日持仓用扣卖出滑点后的模型价估值。收益率分母为累计实际投入。报价为模型估算，日期截至 2026-12-09 的历史样本已用于研究。"
        ),
        f"研究配置使用 {winner}。另存 [config.proposed.yaml](../../config.proposed.yaml)，继承默认配置，建议参数可逐项核查。默认工作流读取 [config.yaml](../../config.yaml)。复算命令在仓库根目录运行。",
        "```powershell\npython -m mrna_monitor.l2_l3_study\n```",
        "输出表中的日期均为美股交易日。CSV 保留数值比例，例如 0.15 表示 15%，随机百分位的范围为 0–100。期权交易日期和原始信号日期分别保留。",
    ]
    (out / "README.md").write_text("\n\n".join(notes) + "\n", encoding="utf-8")
