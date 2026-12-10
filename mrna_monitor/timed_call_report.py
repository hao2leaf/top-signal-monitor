"""Report closed and outstanding positions under the time-based L3 entry rules."""

from pathlib import Path

import pandas as pd

from .cluster_call_report import LEG_FIELDS, cluster_results, money
from .cluster_calls import replay_cluster_calls
from .open_calls import _date, _pct, _summary, post_exit
from .study_report import fmt, table
from .timed_calls import replay_timed_calls

AUDIT_FIELDS = [
    "signal",
    "cluster",
    "codes",
    "accepted",
    "action",
    "prior_signal",
    "prior_add",
    "prior_first_eligible",
    "open_add_signals",
    "scheduled_entry",
    "planned_add",
    "first_eligible",
]
TIMED_LEG_FIELDS = [
    k
    for k in LEG_FIELDS
    if k not in {"variant", "watch_from", "watch_until", "drop_mid_fraction"}
] + ["planned_add", "first_eligible", "last_mark", "mark_roi"]


def closed_stats(positions):
    filled = [p for p in positions if p["entry"] is not None]
    closed = [p for p in filled if p["exit"] is not None]
    rates = pd.Series([p["roi"] for p in closed], dtype=float)
    wins, losses = rates[rates > 0], rates[rates < 0]
    payoff = wins.mean() / -losses.mean() if len(wins) and len(losses) else float("nan")
    paid = sum(100 * p["debit"] for p in closed)
    pnl = sum(p["pnl_usd"] for p in closed)
    return [
        len(filled),
        len(closed),
        len(wins),
        fmt((rates > 0).mean(), True),
        fmt(payoff),
        money(paid),
        money(pnl),
        _pct(pnl / paid if paid else None),
    ]


def write_timed_call_study(market, candidates, calendar, out, source, cfg):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bt = cfg["backtest"]
    timing = bt["timed_call"]
    legs, decisions = replay_timed_calls(market, candidates, timing)
    old, _ = replay_cluster_calls(market, candidates, bt["cluster_call"])
    no_add, _ = replay_cluster_calls(
        market, candidates, bt["cluster_call"], allow_add=False
    )
    bases = [p for p in legs if p["leg"] == "信号仓"]
    adds = [p for p in legs if p["leg"] == "补仓"]
    groups = cluster_results(legs, calendar)
    for p in legs:
        if p["exit"] is not None:
            p.update(post_exit(market, p))
    for name, rows, columns in [
        ("l3_timed_legs.csv", legs, TIMED_LEG_FIELDS),
        ("l3_timed_signals.csv", decisions, AUDIT_FIELDS),
    ]:
        pd.DataFrame.from_records(rows, columns=columns).to_csv(
            out / name,
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
            float_format="%.12g",
        )

    date_from = min(p["start"] for p in bt["periods"])
    sample = market.frame.loc[date_from:]
    if sample.empty:
        raise ValueError("No sessions in evaluation window")
    delay, cooldown = (
        timing["add_after_calendar_days"],
        timing["ignore_sessions_after_add"],
    )
    since = pd.Timestamp(bt["study"]["test_start"])
    recent = [g for g in groups if g["cluster"] >= since]
    settled = [g for g in groups if g["status"] == "已平仓"]
    largest = max(settled, key=lambda g: g["pnl_usd"], default=None)
    criteria = cfg["path_study"]["success"]
    strike_pct = market.cfg["otm_fraction"]
    accepted = sum(d["accepted"] for d in decisions)
    booked = sum(p["entry"] is not None for p in adds)
    closed_early = sum(
        p["exit"] is not None and p["exit"] < p["planned_add"] for p in bases
    )
    rotations = sum(p["reason"] == "新信号换仓" and p["exit"] is not None for p in bases)
    headers = [
        "组合",
        "买入张数",
        "已平",
        "盈利张数",
        "胜率",
        "盈亏比",
        "已平投入 $",
        "净盈亏 $",
        "净盈亏/已平投入",
    ]
    lines = [
        "# MRNA L3 开仓一周后补仓",
        "",
        (
            f"预设成功标准要求扣成本后每单位投入期望值为正，{since.year} 年起的簇胜率至少 "
            f"{criteria['min_oos_win']:.0%}、簇盈亏比至少 {criteria['min_oos_ratio']:.1f}，剔除事件簇后期望值仍须为正。"
            "2026 年 12 月以前的数据已用于研究，最终验证以模拟盘为准。"
        ),
        "",
        (
            f"美东 {sample.index[0].date()} 至 {sample.index[-1].date()}，正股行情来自{source}。"
            f"共 {len(decisions)} 个确认 L3，接受 {accepted} 个，跳过 {len(decisions) - accepted} 个。"
            f"实际补仓 {booked} 张。{closed_early} 笔首仓在补仓日前已卖出。"
            f"因新信号在下一开盘换出仍持有的首仓 {rotations} 次。"
        ),
        "",
        "## 执行规则",
        "",
        (
            f"- 接受 L3 后在下一交易日开盘买一张 call。首仓实际买入满 {delay} 个自然日，在当天开盘补一张。"
            "遇休市顺延到下一个交易日开盘。首仓提前卖出也保留这笔补仓。"
        ),
        (
            f"- 两张分别按各自买入时的正股开盘价取虚值 {strike_pct:.0%} 行权价。"
            f"到期目标从所属 L3 信号日算起，首仓 {market.dte} 天，补仓 {market.add_dte} 天，遇休市向前取最近交易日。"
        ),
        (
            f"- 从接受信号起，到补仓当天以及之后 {cooldown} 个交易日的收盘，新的 L3 都跳过且不排队。"
            f"从补仓后第 {cooldown + 1} 个交易日收盘起可接受新 L3。此限制跨信号簇生效。"
        ),
        (
            "- 接受新 L3 后，下一开盘先卖仍持有的前首仓，再买新首仓。前首仓已有同一开盘的卖单只成交一次。"
            "旧补仓独立管理，新首仓重新安排自己的补仓。"
        ),
        (
            f"- 每张从实际买入日独立计算 {market.hold} 个自然日。未满时，收盘扣成本净收益严格超过 "
            f"{market.early_profit:.0%}，下一开盘卖出。自买入满 {market.hold} 天起，首次收盘净收益大于零，下一开盘卖出。"
            "仍持有到合约到期日，则在该日开盘平仓。"
        ),
        (
            f"- 金额按每张 100 股。期权按 Black–Scholes 估值，IV 为过去 {bt['study']['volatility_window']} 个交易日实际波动率的 {market.book_terms['factor']:g} 倍，"
            f"开盘估值用上一收盘已知波动率。每边每股滑点取权利金的 {market.book_terms['slip_fraction']:.0%} "
            f"与 {market.book_terms['slip_min']:.2f} 美元中的较大值。模型使用理论行权价与到期日。"
        ),
        "",
        "## 结果与对照",
        "",
        *table(
            headers,
            [
                [name, *closed_stats(rows)]
                for name, rows in [
                    ("时间补仓合计", legs),
                    ("其中首仓（相同入场及换仓）", bases),
                    ("其中补仓", adds),
                    ("旧版跌破半价补仓", old),
                    ("全部候选可并仓、不补仓", no_add),
                ]
            ],
        ),
        (
            "胜率与盈亏比均按已平合约计算。盈亏比是盈利合约平均净收益率除以亏损合约平均净亏损率的绝对值。"
            "最后一列按累计权利金投入加权，未平仓的浮动估值另列。合计与其中首仓的美元差额即补仓贡献。"
        ),
        "",
        *table(
            [
                "时间补仓分组",
                "已平簇",
                "盈利簇",
                "簇胜率",
                "平均簇收益",
                "簇收益中位数",
                "簇盈亏比",
                "净盈亏 $",
                "净盈亏/投入",
            ],
            [
                [name, *_summary(rows)]
                for name, rows in [
                    ("全期", groups),
                    (f"{since.year} 年起", recent),
                    (
                        f"{since.year} 年起剔除事件和覆盖未知的簇",
                        [g for g in recent if g["clean"]],
                    ),
                    (
                        "剔除净盈利美元最多的一簇",
                        [g for g in settled if g is not largest],
                    ),
                ]
            ],
        ),
        "## 逐个 L3 的决定",
        "",
        *table(
            [
                "L3 收盘日",
                "决定",
                "原因或旧首仓动作",
                "上一笔补仓开盘日",
                "上一笔允许新 L3 的首日",
                "新首仓计划开盘",
                "新补仓计划开盘",
            ],
            [
                [
                    _date(d["signal"]),
                    "接受" if d["accepted"] else "跳过",
                    d["action"],
                    _date(d["prior_add"]),
                    _date(d["prior_first_eligible"]),
                    _date(d.get("scheduled_entry")),
                    _date(d.get("planned_add")),
                ]
                for d in decisions
            ],
        ),
        "## 逐张执行与盈亏",
        "",
        *table(
            [
                "所属 L3",
                "合约",
                "计划买入",
                "实际买入",
                "行权价 $",
                "到期",
                "触发卖出收盘",
                "实际平仓",
                "持有自然日",
                "原因或状态",
                "净收益",
                "净盈亏 $",
            ],
            [
                [
                    _date(p["signal"]),
                    p["leg"],
                    _date(p["scheduled_buy"]),
                    _date(p["entry"]),
                    money(p.get("strike")),
                    _date(p["expiry"]),
                    _date(p.get("sell_signal")),
                    _date(p["exit"]),
                    p.get("exit_day", "—"),
                    p["reason"] if p["exit"] is not None else p["status"],
                    _pct(p.get("roi")),
                    money(p.get("pnl_usd")),
                ]
                for p in sorted(legs, key=lambda p: p["scheduled_buy"])
            ],
        ),
    ]
    outstanding = [p for p in legs if p["exit"] is None]
    if outstanding:
        lines += [
            "## 截至末日的在途和持仓",
            "",
            *table(
                [
                    "所属 L3",
                    "合约",
                    "状态",
                    "计划买入",
                    "最近估值日",
                    "扣滑点浮动收益",
                    "计划卖出",
                ],
                [
                    [
                        _date(p["signal"]),
                        p["leg"],
                        p["status"],
                        _date(p["scheduled_buy"]),
                        _date(p.get("last_mark")),
                        _pct(p.get("mark_roi")),
                        _date(p.get("scheduled_sell")),
                    ]
                    for p in outstanding
                ],
            ),
        ]
    lines += [
        "[逐张合约及卖后走势](l3_timed_legs.csv) · [全部候选 L3 与冷却截止日](l3_timed_signals.csv)",
        "",
    ]
    path = out / "l3_timed_calls.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
