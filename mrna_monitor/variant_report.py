"""Chinese report for the frozen variant study. CSVs retain full precision."""

import math
from pathlib import Path

import pandas as pd


def num(x, kind="dollar"):
    if pd.isna(x):
        return "—"
    if math.isinf(x):
        return "∞"
    if kind == "pct":
        return f"{x:.2%}"
    return f"{x:,.2f}"


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
        *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        "",
    ]


def describe(c):
    mode = {"weekly": "周度", "monthly": "月度", "legacy": "原到期日"}[c.expiry_mode]
    stop = {
        "low": "信号低点",
        "low97": "低点×0.97",
        "atr": "信号收盘−1.5ATR",
        "none": "无",
    }[c.stop]
    add = {
        "stop": "未破位才补",
        "stop_sma20": "未破位且前收≥SMA20才补",
        "always": "定时补仓",
        "none": f"无补仓，冷却{c.cooldown}日",
        "after_first_profit": "首张已止盈才加第三张",
    }[c.add]
    if c.family == "Baseline":
        return "三周虚值3%，一周后补仓"
    if c.family == "A":
        return f"{stop}，{add}"
    if c.family == "B":
        return f"{mode}{c.dte}天，行权倍数{c.strike_mult:g}，档距${c.step:g}，早期止盈{c.target:.0%}"
    if c.family == "C":
        return f"{mode}{c.dte}天，ATM档距${c.step:g}，首张{c.target:.0%}，次张{c.runner:.0%}，启动{c.activation:.0%}/回落{100 * c.drop:.0f}个百分点，{add}"
    return f"{mode}{c.dte}天，宽{c.width:.0%}，价值目标{c.target:.0%}，{stop}，{add}"


def report(out, cfg, events, cases, champs, scores, neighbors, strict):
    v = cfg["backtest"]["variants"]
    study = cfg["backtest"]["study"]
    names = ["Baseline", "A", "B", "C", "D"]
    iv = cfg["path_study"]["primary_iv"]
    primary = {label: scores[c.key]["all"] for label, c in champs.items()}

    def link(label, c):
        return f"[{label}]({c.key}.csv)"

    b = primary["Baseline"]
    page = [
        "# MRNA L3 看涨期权策略 · 四套开盘执行方案",
        "",
        f"截至 {v['as_of']}，固定 {len(events)} 个 L3 候选。原 Baseline 接受 {b['entries']} 个，买入 {b['units']} 张，累计投入 ${b['capital']:,.2f}，净盈亏 **${b['net']:+,.2f}（{b['roi']:+.2%}）**。每笔买卖日期、行权价和开平仓估值均已与历史逐张账本核对。",
        "",
        (
            f"**事前选取口径。** 用 {study['train_start'][:4]}–{study['train_end'][:4]} 年按信号日归属、期内已经平仓的交易挑参数。"
            "对每组及其一步邻居，先各自剔除训练期净赚美元最多的两笔，再计算这些剩余收益率的第 25 百分位，取此数最高者。"
            "并列依次看邻域中位数、自身训练剔二收益率、训练逐信号收益中位数，最后按默认冷却 10 日及固定参数名排序。"
            f"{study['test_start']} 起单列验证，验证成绩不参与排序。全期只有约 13 笔，每组训练仅约 6 笔，且这段历史此前已用于研究。"
        ),
        "",
        "## 各方案的稳健参数",
        "",
        "美元盈亏按每张 100 股、每组价差两腿各 100 股计算。净盈亏含截止日未平仓头寸的收盘净清算估值。胜率、Profit Factor（PF）、单笔最大亏损和中位数均以两腿或多张合并后的已平信号为单位。",
        "",
    ]
    page += table(
        [
            "方案及逐笔账本",
            "参数",
            "入场 / 张或组 / 未平",
            "累计投入 $",
            "净盈亏 $",
            "投入收益率",
            "胜率",
            "PF",
            "单笔最大亏损 $",
            "已实现最大回撤 $",
        ],
        [
            [
                link(k, champs[k]),
                describe(champs[k]),
                f"{r['entries']} / {r['units']} / {r['open_units']}",
                num(r["capital"]),
                num(r["net"]),
                num(r["roi"], "pct"),
                num(r["win"], "pct"),
                num(r["pf"]),
                num(r["max_loss"]),
                num(r["realized_dd"]),
            ]
            for k in names
            for r in [primary[k]]
        ],
    )
    a1, a2 = primary["A1"], primary["A2"]
    page += [
        (
            f"A2 剔除最赚钱两笔后剩 {a2['ex_top_roi']:.2%}，A1 的相同口径为 {a1['ex_top_roi']:.2%}，Baseline 为 {b['ex_top_roi']:.2%}。"
            f"A1 的全期净盈亏为 ${a1['net']:+,.2f}，已实现最大回撤 ${a1['realized_dd']:,.2f}。代表参数的优势会随衡量口径改变。"
            " [下载五组对比表](comparison.csv)"
        ),
        "",
        "## 盈利集中度与分期",
        "",
    ]
    page += table(
        [
            "方案",
            "剔除 2026-08-07 · 净盈亏 $ / ROI",
            "剔除前两笔盈利 · 净盈亏 $ / ROI",
            "被剔除的两个信号日",
            "信号收益率中位数",
            "训练 ROI（笔数）",
            "验证 ROI（笔数）",
            "盯市最大回撤 $",
        ],
        [
            [
                k,
                num(r["ex_date_net"]) + " / " + num(r["ex_date_roi"], "pct"),
                num(r["ex_top_net"]) + " / " + num(r["ex_top_roi"], "pct"),
                r["dropped"].replace(",", "、") or "—",
                num(r["median_roi"], "pct"),
                f"{num(t['roi'], 'pct')}（{t['entries']}）",
                f"{num(z['roi'], 'pct')}（{z['entries']}）",
                num(r["marked_dd"]),
            ]
            for k in names
            for r in [primary[k]]
            for t, z in [
                (scores[champs[k].key]["training"], scores[champs[k].key]["validation"])
            ]
        ],
    )
    page += [
        "剔除时同时删除该信号下全部合约的净盈亏和投入，以剩余投入重新计算收益率。每组分别识别盈利最大的两个信号。已实现回撤按开盘平仓日期合并现金盈亏，从累计净盈亏前高计算；盯市回撤另计每日收盘尚未平仓的净清算价值，两者都含初始零点。",
        "",
        "## 参数邻域与两个补仓对照",
        "",
        "一步邻居只改变一个设置，数值只走相邻一档，类别可切换一个取值。C1 与 C2 的补仓和冷却结构不同，各自在同结构下比较。下表的范围来自代表参数及其全部邻居。",
        "",
    ]
    page += table(
        [
            "组别",
            "选中参数",
            "邻居数",
            "训练剔二 ROI · 邻域 P25",
            "邻域验证 ROI 最低至最高",
            "全期净盈亏 $",
            "剔二 ROI",
        ],
        [
            [
                link(k, c),
                describe(c),
                len(ns),
                num(r["train_neighbor_q"], "pct"),
                num(min(vals), "pct") + " 至 " + num(max(vals), "pct"),
                num(r["net"]),
                num(r["ex_top_roi"], "pct"),
            ]
            for k in ["A", "A1", "A2", "B", "C", "C1", "C2", "D"]
            for c in [champs[k]]
            for ns in [neighbors[c.key]]
            for vals in [[scores[p]["validation"]["roi"] for p in [c.key, *ns]]]
            for r in [primary[k]]
        ],
    )
    qvals = [primary[k]["train_neighbor_q"] for k in ("A", "B", "C", "D")]
    if max(qvals) < 0:
        page += [
            "四个代表参数在训练期剔除前两笔盈利后的邻域 P25 全部为负。样本中仍有相邻设定对少数大盈利交易敏感。",
            "",
        ]
    if primary["A2"]["marked_dd"] >= b["marked_dd"] - 1e-5:
        page += [
            f"A2 的已实现最大回撤为 ${primary['A2']['realized_dd']:,.2f}，逐日盯市最大回撤为 ${primary['A2']['marked_dd']:,.2f}。Baseline 的逐日盯市回撤为 ${b['marked_dd']:,.2f}。",
            "",
        ]
    sens = pd.read_csv(out / "sensitivity.csv")
    groups = pd.read_csv(out / "earnings_groups.csv")
    page += [
        "[每个相邻组合的训练与验证结果](neighbors.csv) · [训练邻域选择、训练 ROI 最高与全期净利最高参数](selection.csv)",
        "",
        "## 波动率敏感性与财报敞口",
        "",
        "每个波动率倍数都重新定价并重放触发和平仓。下表是训练选定的稳健参数，另两种最优口径及 A2、C2 的相同压力测试见明细。",
        "",
    ]
    sg = sens[sens.period == "all"]
    page += table(
        [
            "方案",
            "IV ×1.0 净盈亏 / ROI",
            "IV ×1.2 净盈亏 / ROI",
            "IV ×1.5 净盈亏 / ROI",
        ],
        [
            [
                k,
                *[
                    num(r.net) + " / " + num(r.roi, "pct")
                    for r in sg[sg.parameter == champs[k].key]
                    .sort_values("iv")
                    .itertuples()
                ],
            ]
            for k in names
        ],
    )
    group = groups[(groups.scope == "信号组合") & (groups.iv == iv)]
    page += table(
        [
            "方案",
            "跨财报 · 信号数 / 净盈亏 $ / ROI",
            "未跨财报 · 信号数 / 净盈亏 $ / ROI",
        ],
        [
            [
                k,
                *[
                    f"{r.entries} / {num(r.net)} / {num(r.roi, 'pct')}"
                    for r in group[group.parameter == champs[k].key]
                    .sort_values("earnings", ascending=False)
                    .itertuples()
                ],
            ]
            for k in names
        ],
    )
    page += [
        "财报日期逐季来自公司业绩发布及 SEC 附件。本表覆盖的 28 次均在美东开盘前发布，持仓日满足买入日 < 财报日 ≤ 卖出日才算承担财报跳空，未平仓按截止日。组合内任一实持仓跨财报则全笔归入跨财报组，空仓间隔排除。CSV 另有逐张或逐价差组的口径。[财报日期及逐条来源](earnings_calendar.csv) · [Moderna 财报汇总](https://investors.modernatx.com/quarterly-results) · [发布时间记录](https://seasonalitycharts.com/mrna/)",
        "",
        "[全部 IV 敏感性汇总](sensitivity.csv) · [所有参数的财报分组](earnings_groups.csv)",
        "",
        "## 执行与估值口径",
        "",
        "所有买卖均在开盘。L3 收盘后下一交易日买入，收盘退出条件在下一交易日开盘执行，到期日仍持有则在该日开盘平仓。买入日为第 0 天。开盘只用上一交易日收盘已知的 20 日年化对数收益波动率；收盘按当日更新。Black–Scholes 使用交易所实际开收盘时刻、零利率和零股息。行权价、到期日和成交价是模型估算，缺少历史挂牌链和真实买卖报价。",
        "",
        "- **A / A2** 沿用 Baseline 的理论行权价及到期日。收盘严格跌破信号低点、低点×0.97 或信号收盘−1.5×信号日 ATR14 即触发。ATR 参考线在信号日固定。自首仓买入至计划补仓前一收盘，曾经跌破即取消补仓，已回到参考线上也不恢复。A2 额外要求前收 ≥ SMA20。其余沿用未满 14 日净赚严格超过 150%、满 14 日首次净盈利的退出规则。",
        "- **B** 每张按实际买入日加 DTE，分别试周度周五和每月第三个周五，两者均取实际到期日不晚于目标日的最近一个，周五休市回退至上一交易日。目标价按指定档距四舍五入，正中间取较高档。补仓固定在首仓满七个自然日后的首个交易日，即使首仓已止损也执行。第 21 个自然日起在首个可判断收盘排次开盘卖出。",
        "- **C / C2** 首日两张均为 45 天 ATM，第一张按 TP1 平仓，仍受结构止损、首仓换仓及到期约束。跑利润张按 TP2、收盘收益回撤及第 25 个自然日起的时间止损，任一达到即排下一开盘卖出。移动回撤按百分点，峰值只认收盘。C1 在买入后的第 5 或第 10 个交易日收盘重新接信号。C2 在原定第 7 天补仓开盘前，若前一收盘时第一张已经按 TP1 成交且实赚为正，则用当时价格再买一张同规格跑利润 call，可另投本金。第三张从自己的买入日计时。",
        "- **D** 同到期买入理论 ATM、卖出开盘价×(1+宽度)的 call，保留指定的精确价差宽度。两腿分别估值、逐腿扣双边滑点。收盘价差理论净值达到宽度乘指定比例时止盈。计算成本为净权利金加两腿开仓滑点，卖出时再扣两腿平仓滑点。D 同时列出 A 的三种结构止损及两种补仓条件。",
        "- **有预定补仓的方案** 均沿用原定补仓日和其后 3 个交易日的锁定，取消加单仍保留原定等待期。新 L3 得以接纳时，下一开盘先卖原首仓，保留原补仓或跑利润仓。结构止损优先，已排同一开盘的卖单只成交一次。",
        f"- **滑点核对** 每股每边取 max(权利金×5%, $0.10)。历史 Baseline 对卖出净回收设零下限，与原账逐笔相同。A–D 和严格滑点对照完整扣费。用同一原策略仅改为完整扣费，净盈亏为 ${scores[strict.key]['all']['net']:,.2f}，相差 ${b['net'] - scores[strict.key]['all']['net']:.2f}。[同规则严格扣费账本]({strict.key}.csv)",
        "- **盈亏口径** 累计投入按历次实际开仓支出相加。PF 为已平信号的正美元盈亏合计 / 负美元盈亏绝对值合计。单笔最大亏损为完整信号组合的亏损绝对值。逐期与剔除统计均按信号日归属。未平仓金额只作估值，逐笔保留实际空白卖出日期。",
        "",
        "## 完整数据与复现",
        "",
        f"共 {len(cases) - 1} 套调整参数，另有原版及严格滑点对照。每组逐笔 CSV 的文件名是汇总表的 parameter 加 .csv。更改 IV 的账本带 _iv 后缀。逐笔表保留原交易账本的列序，并增加价差长短腿价格、逐腿滑点、结构位及期末估值。",
        "",
        "[全网格汇总](grid.csv) · [全网格分期](grid_by_period.csv) · [A 汇总](A_summary.csv) · [B 汇总](B_summary.csv) · [C 汇总](C_summary.csv) · [D 汇总](D_summary.csv)",
        "",
        "[各信号净盈亏](campaigns.csv) · [20 个候选的接纳及取消补仓记录](decisions.csv) · [逐日累计盈亏](equity.csv) · [固定行情](../l2_diagnostics/prices.csv.gz) · [冻结 L3 候选](../l2_combined/l3_calls/l3_timed_signals.csv)",
        "",
        "汇总 CSV 的 entries / units / settled / open_units 分别为入场信号数、合约或组数、已平信号数、未平张或组数。capital、net、roi 为累计投入、含期末估值的净盈亏和投入收益率。realized 和 unrealized 单列已实现与浮动盈亏。ex_date、ex_top 分别对应剔除指定日期和剔除盈利最大的两个信号。CSV 的收益率均以小数表示。参数摘要里不适用的数值轴用 0 占位，legacy 的期限和止盈阈值取原策略配置。",
        "",
        "在项目根目录执行 `python -m mrna_monitor.variant_study --run` 可离线重现全部输出。研究参数位于 `config.yaml` 的 `backtest.variants`，默认关闭。",
        "",
    ]
    (Path(out) / "README.md").write_text("\n".join(page), encoding="utf8")
