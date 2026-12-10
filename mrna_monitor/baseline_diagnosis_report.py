"""Chinese report for the frozen Baseline diagnostics."""

import numpy as np

from .a_robustness import EXCLUDE
from .baseline_diagnosis import CLASSES, COMPONENTS
from .study_report import table

LABELS = {"train": "训练期", "oos": "样本外"}
GREEK_LABELS = (
    "Delta（方向）",
    "Gamma（凸性）",
    "Theta（时间）",
    "Vega（波动率）",
    "滑点",
    "单列点差",
)
CONTROL_LABELS = {
    "option": "Baseline 期权",
    "stock": "等 delta 正股",
    "zero_cost": "无成本期权",
}


def num(x):
    return f"{x:,.2f}" if np.isfinite(x) else "—"


def pct(x):
    return f"{x:.2%}" if np.isfinite(x) else "—"


def day(x):
    return x.strftime("%Y-%m-%d")


def describe_gap(x):
    return ("少赚" if x < 0 else "多赚") + " $" + num(abs(x))


def render_report(trades, attribution, profiles, timing, raw, controls):
    agg = attribution[attribution.row_type == "summary"].set_index("group")
    losers, total = agg.loc["losses"], agg.loc["all"]
    wrong_option = agg.loc[CLASSES[1]]
    exceptional = trades[trades.signal_date == EXCLUDE]
    paid, net = exceptional.option_cost_usd.sum(), exceptional.realized_pnl_usd.sum()
    full, oos = profiles.set_index("sample").loc[["全期", "样本外"]].itertuples()
    timed = timing.sort_values("horizon_sessions")
    ranks = {
        k: " / ".join(
            f"{x:.2f}" for x in timed[timed.split == k].mean_random_percentile
        )
        for k in LABELS
    }
    control_net = controls.pivot(index="sample", columns="instrument", values="net")
    diff = control_net.option - control_net.stock
    positive_stock = trades[trades.stock_return > 0]
    extreme_capture = trades.loc[trades.capture_rate.idxmax()]
    lines = [
        "# MRNA L3 Baseline 收益诊断 · 截至 2026-12-09",
        "",
        f"1. **正股择时。** 5 / 10 / 20 / 40 / 60 个交易日的平均远期收益在同段随机组中的百分位，训练期依次为 {ranks['train']}，样本外为 {ranks['oos']}。",
        f"2. **期权转化。** {len(trades)} 张合约平均捕获率 {pct(trades.capture_rate.mean())}，中位数 {pct(trades.capture_rate.median())}。其中 {int(wrong_option.contracts)} 张方向对但亏钱，合计亏损 ${num(-wrong_option.realized_pnl_usd)}。",
        f"3. **亏损来源。** {int(losers.contracts)} 张亏损合约共亏 ${num(losers.gross_losing_pnl_usd)}。相对这笔亏损，Theta 占 {pct(losers.theta_usd_loss_share)}、Vega 占 {pct(losers.vega_usd_loss_share)}、滑点占 {pct(losers.slippage_usd_loss_share)}。正 Gamma 抵消了相当于亏损额 {pct(-losers.gamma_usd_loss_share)} 的损失。",
        f"4. **等 delta 对照。** 期权全期比正股{describe_gap(diff['全期'])}，剔除 2026-08-07 后{describe_gap(diff['剔除 2026-08-07'])}。期权在两种口径下的累计投入收益率都更高。",
        f"5. **限制回报的首要因素是时间衰减。** 全期 Theta 消耗 ${num(-total.theta_usd)}，是最大的净负贡献。2026-08-07 一个信号贡献全期利润的 {pct(net / full.net)}，剔除后 Baseline 投入收益率为 {pct(controls[(controls['sample'] == '剔除 2026-08-07') & (controls.instrument == 'option')].roi.iloc[0])}。",
        "",
        "## 收益集中度与资金占用",
        "",
        f"2026-08-07 收盘信号对应两张合约，分别于 {day(exceptional.entry.min())} 和 {day(exceptional.entry.max())} 开盘买入。该信号占样本外净利润的 **{pct(net / oos.net)}**，占全期净利润的 **{pct(net / full.net)}**。",
        "",
    ]
    exceptional_rows = [
        [
            r.leg,
            day(r.entry),
            day(r.exit),
            num(r.option_cost_usd),
            num(r.realized_pnl_usd),
            f"{r.option_return:.2f}×",
            f"{1 + r.option_return:.2f}×",
        ]
        for r in exceptional.itertuples()
    ]
    exceptional_rows.append(
        [
            "合计",
            "—",
            "—",
            num(paid),
            num(net),
            f"{net / paid:.2f}×",
            f"{1 + net / paid:.2f}×",
        ]
    )
    lines.extend(
        table(
            [
                "合约",
                "买入日",
                "平仓日",
                "投入 $",
                "净盈亏 $",
                "净赚 / 投入",
                "回收 / 投入",
            ],
            exceptional_rows,
        )
    )
    lines.extend(
        table(
            [
                "按信号日分段",
                "净盈亏 $",
                "累计投入 $",
                "累计投入收益率",
                "峰值占用 $（首次达峰日）",
                "净盈亏 / 峰值",
                "按峰值占用年化",
            ],
            [
                [
                    r.sample,
                    num(r.net),
                    num(r.cost),
                    pct(r.roi),
                    f"{num(r.peak)}（{day(r.peak_day)}）",
                    pct(r.on_peak),
                    pct(r.annualized),
                ]
                for r in profiles.itertuples()
            ],
        )
    )
    lines.extend(
        table(
            [
                "分段",
                "在仓交易日 / 全部交易日",
                "在仓交易日占比",
                "在仓自然日 / 全部自然日",
                "在仓自然日占比",
            ],
            [
                [
                    r.sample,
                    f"{r.invested_sessions} / {r.sessions}",
                    pct(r.invested_fraction),
                    f"{r.invested_calendar_days} / {r.calendar_days}",
                    pct(r.invested_calendar_fraction),
                ]
                for r in profiles.itertuples()
            ],
        )
    )
    lines += [
        "训练期为 2020-01-01 至 2022-12-31，样本外为 2023-01-01 至 2026-12-09。按信号日归入整笔现金流。累计投入加总各次买入实付权利金。峰值占用取同时持有的原始实付权利金之和的最高值，同一开盘先释放平仓本金再计入新仓。按峰值年化以整个分段为期，公式为 `(1 + 净盈亏 / 峰值占用) ^ (365.2425 / 分段自然日数) − 1`，假设空闲现金回报为零。",
        "",
        "在仓从买入开盘起计至卖出开盘前，重叠持仓的日期只计一次。自然日列把周末及休市日按上一个交易日持仓状态计入。2023–2025 年没有候选信号，样本外的 13 个候选、7 笔信号交易均发生在 2026 年。",
        "",
        "## 正股择时与随机日期",
        "",
        "表中 P 为经验百分位。例如 P98 表示信号统计量超过约 98% 的随机组。上涨比例按远期收盘严格高于信号日收盘计算。每行的两个无条件均值分别使用同一分段、整个 2020-01-01 至 2026-12-09 期间所有有完整远期价格的 MRNA 起始交易日。",
        "",
    ]

    def rank_cell(r, name):
        return f"{pct(r[name])} · P{r[name + '_random_percentile']:.2f}"

    timing_ordered = timing.sort_values(
        ["split", "horizon_sessions"],
        key=lambda col: col.map({"train": 0, "oos": 1}) if col.name == "split" else col,
    )
    lines.extend(
        table(
            [
                "分段",
                "交易日",
                "可观测 / 候选",
                "均值 · 百分位",
                "中位数 · 百分位",
                "上涨比例 · 百分位",
                "任意日均值 · 同段 / 全期",
            ],
            [
                [
                    LABELS[r["split"]],
                    r["horizon_sessions"],
                    f"{r['observed_count']} / {r['candidate_count']}",
                    rank_cell(r, "mean"),
                    rank_cell(r, "median"),
                    rank_cell(r, "up_rate"),
                    f"{pct(r['unconditional_split_mean'])} / {pct(r['unconditional_full_mean'])}",
                ]
                for r in timing_ordered.to_dict("records")
            ],
        )
    )
    lines += [
        "随机基准固定种子 20261210，每个分段、每个期限抽 10,000 组。每组在同段 MRNA 交易日中等概率无放回抽取与候选相同的日期数，按能否观察到完整期限分别抽取，使有效样本数也相同。各组之间可重复。百分位用低于观测值的比例加相等比例的一半。P100 表示这 10,000 组中的经验排名。候选可出现在同一簇，远期窗口也会重叠。起始日决定分段，远期可跨分段边界。样本外信号集中在 2026 年，随机基准覆盖 2023–2026 年，因此排名也包含年份间的行情差异。",
        "",
        "下表列出全部 20 个候选，含冷却期内跳过的 7 个。收益从信号日收盘算起，未走完的窗口留空。逐日线的最高、最低用于计算同一期限的 MFE、MAE，从次日开始并纳入零起点，MFE 记正向幅度，MAE 以负数表示下跌。逐信号数值、有效交易日数和随机区间见明细。[择时明细与随机基准](timing_vs_random.csv)",
        "",
    ]
    matrix = raw.pivot(
        index="signal_date", columns="horizon_sessions", values="forward_return"
    ).sort_index()
    lines.extend(
        table(
            ["L3 收盘日", *[f"{n} 日收益" for n in matrix.columns]],
            [[day(idx), *[pct(x) for x in row]] for idx, row in matrix.iterrows()],
        )
    )
    lines += ["## 期权怎样转化正股涨幅", ""]
    lines.extend(
        table(
            ["持仓方向与结果", "合约数", "合计净盈亏 $"],
            [
                [c, int(agg.loc[c, "contracts"]), num(agg.loc[c, "realized_pnl_usd"])]
                for c in CLASSES
            ],
        )
    )
    lines += [
        f"平均捕获率 {pct(trades.capture_rate.mean())}，中位数 {pct(trades.capture_rate.median())}。只看正股上涨的 {len(positive_stock)} 张，平均 {pct(positive_stock.capture_rate.mean())}，中位数 {pct(positive_stock.capture_rate.median())}。{day(extreme_capture.signal_date)} 的{extreme_capture.leg}标的仅变动 {pct(extreme_capture.stock_return)}，期权回报 {pct(extreme_capture.option_return)}，两个负数相除得到 {extreme_capture.capture_rate:.2f} 倍，拉高了整体均值。",
        "",
        f"方向按持仓时段开盘到开盘的正股收益分类。26 张合约均无零收益平局。下面 {int(wrong_option.contracts)} 张合约的正股均上涨，但低于其实际平仓时点的保本涨幅。",
        "",
    ]
    lines.extend(
        table(
            [
                "信号日",
                "合约",
                "正股涨幅",
                "出场日保本涨幅",
                "期权收益率",
                "实亏 $",
                "Theta $",
                "Vega $",
                "滑点 $",
            ],
            [
                [
                    day(r.signal_date),
                    r.leg,
                    pct(r.stock_return),
                    pct(r.actual_exit_breakeven_return),
                    pct(r.option_return),
                    num(r.realized_pnl_usd),
                    num(r.theta_usd),
                    num(r.vega_usd),
                    num(r.slippage_usd),
                ]
                for r in trades[trades.trade_class == CLASSES[1]].itertuples()
            ],
        )
    )
    lines += [
        f"入场 IV 的中位数为 {pct(trades.entry_iv.median())}，在过去一年中的中位排名为 P{trades.prior_year_iv_percentile.median():.2f}。实际持有期中位数为 {trades.holding_sessions.median():.0f} 个交易日，实际出场保本涨幅的中位数为 {pct(trades.actual_exit_breakeven_return.median())}。该门槛随合约剩余时间和当时波动率变化。",
        "",
        "每笔使用冻结的行权价和 NYSE 开收盘时刻，到期时刻为到期交易日收盘。IV 取 20 日年化已实现波动率 ×1.2，开盘用前收值，收盘用当日值。这里的 IV 是模型输入。其百分位比较之前 252 个交易日的可用开盘模型 IV，排除本次开盘。每笔 CSV 同时给出理论中价、实付权利金及各自占股价的比例。",
        "",
        "捕获率等于扣成本期权收益率除以「实际正股收益率 × 入场杠杆」，入场杠杆为 delta × 正股开盘价 / 期权中价。分母为零时留空。到期保本分别给出行权口径（行权价加每股实付权利金）和按模型滑点卖出内在价值的口径。实际出场保本用出场开盘已知的 IV、精确剩余时间和两边成本，反解净卖出回收恰好等于买入支出的股价。该数值为事后诊断。",
        "",
        "持仓正股 MFE 包含买入日至平仓前一交易日的日内最高价及平仓开盘价，附达峰的自然日数和交易日数。期权 MFE 以零为起点，在每次开盘、收盘的模型净清算值和实际卖出中取最高浮盈。回吐等于这一峰值减实际净盈亏。另列仅开盘可实现的峰值，以及用当日正股最高价、前收 IV 和既有盘中高点估值方法推算的 MFE 与回吐。日线无法还原实际盘中期权报价。[26 张合约逐笔明细](baseline_trade_diagnostics.csv)",
        "",
        "## 盈亏归因",
        "",
    ]
    lines.extend(
        table(
            [
                "分项",
                "全部合约 $",
                "剔除 2026-08-07 $",
                "亏损合约 $",
                "占净亏损合约损失（抵消为负）",
                "占全体合约各负分项",
            ],
            [
                [
                    n,
                    num(total[k]),
                    num(agg.at["ex_aug07", k]),
                    num(losers[k]),
                    pct(losers[k + "_loss_share"] if abs(losers[k]) > 1e-9 else 0),
                    pct(total[k + "_gross_component_share"]),
                ]
                for k, n in zip(COMPONENTS, GREEK_LABELS)
            ]
            + [
                [
                    "合计",
                    num(total.realized_pnl_usd),
                    num(agg.at["ex_aug07", "realized_pnl_usd"]),
                    num(losers.realized_pnl_usd),
                    "100.00%",
                    "100.00%",
                ]
            ],
        )
    )
    lines += [
        f"倒数第二列的分母为所有净亏损合约的亏损绝对值之和 ${num(losers.gross_losing_pnl_usd)}。各分项用同一批合约的带符号贡献计算，正贡献抵消损失，故某项占比可以超过 100%。最后一列把全部 26 张合约各负分项的绝对金额相加，分母为 ${num(total.gross_component_losses_usd)}。",
        "",
        "在持仓期间逐段连接开盘、收盘、次日开盘的模型状态。每段对股价、剩余时间、IV 的六种变更次序逐一重估后等权平均，将相互影响平摊。股价贡献拆为起点 delta × 股价变化及同一时间、IV 下曲率产生的其余价差（等价于沿股价变化积分 gamma）。时间、IV 的有限重估分别归入 theta、vega。固定利率沿用原模型。滑点按真实扣到账本的开仓及卖出费用列负值，期权回收沿用零下限。账本没有独立买卖报价，显式点差成本记 0，实际点差在现有数据中无法单独辨认。[期权希腊字母定义（OIC）](https://www.optionseducation.org/advancedconcepts/volatility-the-greeks)",
        "",
        f"逐腿分项之和与冻结账本的最大绝对差为 {trades.reconciliation_error_usd.abs().max():.2e} 美元。[逐笔归因与分类汇总](pnl_attribution.csv)",
        "",
        "## 相同成交日期的对照",
        "",
    ]
    lines.extend(
        table(
            [
                "范围",
                "工具",
                "累计投入 $",
                "净盈亏 $",
                "累计投入收益率",
                "逐日最大回撤 $",
            ],
            [
                [
                    r.sample,
                    CONTROL_LABELS[r.instrument],
                    num(r.cost),
                    num(r.net),
                    pct(r.roi),
                    num(r.drawdown),
                ]
                for r in controls.itertuples()
            ],
        )
    )
    lines += [
        "正股股数固定为入场 delta × 合约乘数 100 × 张数，允许碎股，按相同日期的开盘价买卖，持有期间不再平衡。正股使用价格回报，交易费用按零计。无成本期权使用原行权价、原成交时点的 BS 中价，取消滑点并保留原退出日。三者各用自身净利润除以累计买入支出。剔除指定日期时，同时移除该信号的首仓、补仓及对应投入。",
        "",
        "最大回撤为逐日累计盈亏从峰到谷的最大美元落差，起点为零。持仓日按收盘净清算值，平仓日在开盘锁定已实现盈亏，同日所有仓位合并。等 delta 正股所需投入较高，因此美元盈亏和投入收益率给出不同的排序。",
        "",
        "冻结的数据包括 20 个收盘确认候选、13 个实际入场信号、26 张已平仓合约。运行 `python -m mrna_monitor.baseline_diagnosis` 可离线复现。[日线快照](l2_diagnostics/prices.csv.gz) · [L3 候选](l2_combined/l3_calls/l3_timed_signals.csv) · [Baseline 成交账](variants/Baseline_timed.csv)",
        "",
    ]
    return "\n".join(lines)
