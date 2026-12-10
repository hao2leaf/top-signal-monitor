"""Trade, portfolio and signal-decision reports for the first-week L3 add policy."""

from collections import defaultdict
from pathlib import Path

import pandas as pd

from .call_addon import OPEN_ONLY
from .cluster_calls import replay_cluster_calls
from .open_calls import _date, _day, _pct, _summary, post_exit
from .study_report import fmt, table

MAIN = "新规则"
FIXED = "首周从本簇首仓起算"
RESET = "首周从新信号仓重新起算"
NO_ADD = "同一批信号可并仓，不补仓"
VISIBLE = "新规则，仅旧推送信号"
FIRST_TWO = "仅交易每簇前两个 L3"
PREVIOUS = "上版不补仓，先平再开"

LEG_FIELDS = [
    "variant",
    "cluster",
    "signal",
    "codes",
    "leg",
    "buy_signal",
    "scheduled_buy",
    "entry",
    "entry_spot",
    "strike",
    "entry_mid",
    "entry_slip",
    "debit",
    "expiry",
    "regular_from",
    "watch_from",
    "watch_until",
    "drop_mid_fraction",
    "sell_signal",
    "signal_roi",
    "scheduled_sell",
    "exit",
    "exit_day",
    "exit_trading_days",
    "exit_spot",
    "exit_mid",
    "exit_slip",
    "proceeds",
    "reason",
    "status",
    "pnl_usd",
    "roi",
    "event_group",
    "events",
    "observation",
    "peak_date",
    "peak_day",
    "peak_spot",
    "peak_stock_from_exit",
    "peak_stock_from_entry",
    "new_high_since_entry",
    "peak_time_basis",
    "peak_iv",
    "peak_mid",
    "peak_premium_gain",
    "peak_net_roi",
    "peak_net_time_low",
    "peak_net_time_high",
    "later_open_date",
    "later_open_day",
    "later_open_spot",
    "later_open_stock_from_exit",
    "later_open_net_roi",
]
AUDIT_FIELDS = [
    "variant",
    "signal",
    "cluster",
    "ordinal",
    "scheduled_open",
    "action",
    "used_at_close",
    "old_bases",
    "live_extra",
    "replaced",
    "retired_eligibility",
    "new_can_add",
    "superseded_drop",
]


def cluster_results(legs, calendar):
    grouped = defaultdict(list)
    for p in legs:
        if p["exit"] is not None:
            p["event_group"], p["events"] = calendar.classify(
                _date(p["entry"]), _date(p["exit"])
            )
        grouped[p["cluster"]].append(p)
    results = []
    for cluster, positions in grouped.items():
        paid = sum(100 * p["debit"] for p in positions if p["entry"] is not None)
        realized = sum(p["pnl_usd"] for p in positions if p["exit"] is not None)
        closed = all(p["exit"] is not None for p in positions)
        results.append(
            {
                "cluster": pd.Timestamp(cluster),
                "signals": sum(p["leg"] != "补仓" for p in positions),
                "adds": sum(
                    p["leg"] == "补仓" and p["entry"] is not None for p in positions
                ),
                "status": "已平仓" if closed else "在途或持仓",
                "debit_usd": paid,
                "pnl_usd": realized,
                "roi": realized / paid if closed else None,
                "clean": closed
                and all(p["event_group"] == "无事件" for p in positions),
            }
        )
    return results


def max_concurrent(legs):
    changes = defaultdict(int)
    for p in legs:
        if p["entry"] is not None:
            changes[p["entry"]] += 1
        if p["exit"] is not None:
            changes[p["exit"]] -= 1
    active = peak = 0
    for day in sorted(changes):
        active += changes[day]
        peak = max(peak, active)
    return peak


def money(value):
    return "—" if pd.isna(value) else f"{value:,.2f}"


def counts_and_cash(legs, outcomes):
    closed = [p for p in legs if p["exit"] is not None]
    paid = sum(t["debit_usd"] for t in outcomes if t["status"] == "已平仓")
    totals = _summary(outcomes)
    return [
        len(closed),
        sum(p["roi"] > 0 for p in closed),
        sum(p["leg"] == "补仓" for p in closed),
        sum(p["reason"] == "同簇换仓" for p in closed),
        max_concurrent(legs),
        f"{totals[1]}/{totals[0]}",
        totals[4],
        money(paid),
        totals[6],
        totals[7],
    ]


def write_cluster_study(market, candidates, visible, calendar, out, source, cfg):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = cfg["backtest"]["cluster_call"]
    restart = settings["restart_window_on_new_entry"]
    visible_days = {e["date"] for e in visible}
    published = [e for e in candidates if e["date"] in visible_days]
    occurrences = defaultdict(int)
    first_two = []
    for e in sorted(candidates, key=lambda event: event["date"]):
        occurrences[e["cluster"]] += 1
        if occurrences[e["cluster"]] <= 2:
            first_two.append(e)
    cases = [
        (MAIN, candidates, settings, True),
        (
            FIXED if restart else RESET,
            candidates,
            {**settings, "restart_window_on_new_entry": not restart},
            True,
        ),
        (NO_ADD, candidates, settings, False),
        (VISIBLE, published, settings, True),
        (FIRST_TWO, first_two, settings, True),
    ]
    variants, decisions = {}, []
    for name, signals, window, allow in cases:
        legs, log = replay_cluster_calls(market, signals, window, allow_add=allow)
        variants[name] = legs
        decisions.extend(dict(row, variant=name) for row in log)
    _, original = market.run(visible, OPEN_ONLY, calendar)
    variants[PREVIOUS] = original
    totals = {name: cluster_results(legs, calendar) for name, legs in variants.items()}
    all_legs = []
    for name, legs in variants.items():
        for p in legs:
            r = {**p, "variant": name}
            if p["exit"] is not None:
                r.update(post_exit(market, p))
            all_legs.append(r)
    trades = pd.DataFrame.from_records(all_legs, columns=LEG_FIELDS)
    for k in ["exit_day", "exit_trading_days", "peak_day", "later_open_day"]:
        trades[k] = trades[k].astype("Int64")
    audit = pd.DataFrame.from_records(decisions, columns=AUDIT_FIELDS)
    for df, name in [
        (trades, "l3_cluster_legs.csv"),
        (audit, "l3_cluster_signals.csv"),
    ]:
        df.to_csv(
            out / name,
            index=False,
            date_format="%Y-%m-%d",
            float_format="%.12g",
            encoding="utf-8-sig",
        )

    current = trades[trades.variant.eq(MAIN)].sort_values(["scheduled_buy", "signal"])
    operations = audit[audit.variant.eq(MAIN) & audit.ordinal.gt(1)]
    first = min(p["start"] for p in cfg["backtest"]["periods"])
    sample = market.frame.loc[first:]
    if sample.empty:
        raise ValueError("No sessions in evaluation window")
    test = pd.Timestamp(cfg["backtest"]["study"]["test_start"])
    criteria = cfg["path_study"]["success"]
    recent = [c for c in totals[MAIN] if c["cluster"] >= test]
    settled = [c for c in totals[MAIN] if c["status"] == "已平仓"]
    without_biggest = list(settled)
    if without_biggest:
        without_biggest.remove(max(settled, key=lambda c: c["pnl_usd"]))
    extra = current[current.leg.eq("补仓") & current.status.eq("已平仓")]
    main_closed = {c["cluster"]: c["pnl_usd"] for c in settled}
    control_closed = {
        c["cluster"]: c["pnl_usd"] for c in totals[NO_ADD] if c["status"] == "已平仓"
    }
    matched_clusters = main_closed.keys() & control_closed.keys()
    cash_difference = sum(main_closed[k] - control_closed[k] for k in matched_clusters)
    extra_pnl = extra[
        extra.cluster.map(pd.Timestamp).isin(matched_clusters)
    ].pnl_usd.sum()
    pending_peaks = current[
        current.status.eq("已平仓") & current.observation.eq("数据尚未覆盖到期日")
    ]
    clock_description = (
        "接过资格的新信号仓实际买入日" if restart else "本簇第一张信号仓实际买入日"
    )
    lines = [
        "# MRNA L3 首周跌破半价补仓（历史对照）",
        "",
        "当前策略和逐笔结果见 [L3 按时间补仓](l3_timed_calls.md)。",
        "",
        (
            f"美东 {sample.index[0].date()} 至 {sample.index[-1].date()}。正股来自{source}。"
            f"共 {len(candidates)} 个通过公式、趋势筛选和信号去重的收盘 L3，归入 {len(totals[MAIN])} 个簇。原推送回放保留 {len(visible)} 个。"
        ),
        "",
        (
            f"预设标准沿用扣成本的每单位投入期望值大于零，{test.year} 年起胜率至少 {criteria['min_oos_win']:.0%}、"
            f"盈亏比至少 {criteria['min_oos_ratio']:.1f}，剔除财报与配置事件后期望值仍为正。"
            "同簇仓位有关联，以下用每个簇的合计净收益率评价。2026 年 12 月之前的行情已经用于研究，最终验证以之后的模拟盘为准。"
        ),
        "",
        "[所有版本逐张合约与卖后高点](l3_cluster_legs.csv) · [每个 L3 的仓位决策](l3_cluster_signals.csv)",
        "",
        "## 对照结果",
        "",
        *table(
            [
                "策略",
                "已平合约",
                "盈利合约",
                "补仓数",
                "主动换仓数",
                "最多同时持有",
                "盈利簇/已平簇",
                "簇收益中位数",
                "累计投入 $",
                "净盈亏 $",
                "净盈亏/累计投入",
            ],
            [
                [name, *counts_and_cash(legs, totals[name])]
                for name, legs in variants.items()
            ],
        ),
        (
            "一张合约按 100 股计。簇收益以该簇全部实际买入支出为分母。总净盈亏除以累计投入不含复利，也不代表账户年化收益。"
            "“同一批信号可并仓，不补仓”也买入每个 L3，仅去掉补仓及由已补仓触发的换仓。“上版”沿用原信号发布和持仓去重。另列每簇仅交易前两个 L3 的对照，用来核查把换仓规则延用到第三个信号对结果的影响。"
        ),
        "",
        (
            f"在两版都已平仓的 {len(matched_clusters)} 个簇中，新规则比同信号不补仓的净盈亏相差 {money(cash_difference)} 美元。"
            f"其中补仓合约贡献 {money(extra_pnl)} 美元，同簇换仓改变信号仓退出时间的贡献为 {money(cash_difference - extra_pnl)} 美元。各小计用未舍入金额计算。"
        ),
        "",
        *table(
            [
                "新规则分组",
                "已平簇",
                "盈利簇",
                "簇胜率",
                "平均簇收益",
                "中位数",
                "盈亏比",
                "净盈亏 $",
                "净盈亏/累计投入",
            ],
            [
                ["全期", *_summary(totals[MAIN])],
                [f"{test.year} 年以来", *_summary(recent)],
                [
                    f"{test.year} 年以来·剔除含事件簇",
                    *_summary([g for g in recent if g["clean"]]),
                ],
                ["剔除净盈利美元最多的一簇", *_summary(without_biggest)],
            ],
        ),
        "## 补仓动作",
        "",
        *table(
            [
                "所属 L3",
                "跌破日",
                "原期权剩余比例",
                "补仓开盘买入",
                "行权价 $",
                "到期",
                "平仓日",
                "买入后",
                "净收益",
                "净盈亏 $",
            ],
            [
                [
                    _date(t.signal),
                    _date(t.buy_signal),
                    fmt(t.drop_mid_fraction, True),
                    _date(t.entry),
                    money(t.strike),
                    _date(t.expiry),
                    _date(t.exit),
                    _day(t.exit_day),
                    _pct(t.roi),
                    money(t.pnl_usd),
                ]
                for t in extra.itertuples()
            ],
        ),
        "## 同簇后续 L3",
        "",
        *table(
            [
                "簇首",
                "新 L3",
                "簇内第几个",
                "次日开盘",
                "动作",
                "换出的信号仓所属 L3",
                "收盘仍在的补仓所属 L3",
                "新仓可补",
            ],
            [
                [
                    t.cluster,
                    _date(t.signal),
                    t.ordinal,
                    _date(t.scheduled_open),
                    t.action,
                    _date(t.replaced),
                    t.live_extra or "—",
                    "是" if t.new_can_add else "否",
                ]
                for t in operations.itertuples()
            ],
        ),
        "## 新规则逐张合约",
        "",
        *table(
            [
                "所属 L3",
                "合约",
                "买入日",
                "到期日",
                "平仓日",
                "买入后",
                "平仓原因",
                "实际买入支出 $",
                "净收益",
                "净盈亏 $",
            ],
            [
                [
                    _date(t.signal),
                    t.leg,
                    _date(t.entry),
                    _date(t.expiry),
                    _date(t.exit),
                    _day(t.exit_day),
                    t.reason if pd.notna(t.reason) else t.status,
                    money(100 * t.debit) if pd.notna(t.debit) else "—",
                    _pct(t.roi),
                    money(t.pnl_usd),
                ]
                for t in current.itertuples()
            ],
        ),
        f"逐笔 CSV 中有 {len(pending_peaks)} 张合约已经平仓，卖后高点观察期仍未结束。这些高点待日线覆盖各自到期日后填写。",
        "",
        "## 执行口径",
        "",
        (
            f"- 买入日记为 T0。每个收盘确认的 L3 在下一交易日开盘买一张虚值 {market.cfg['otm_fraction']:.0%} 的 call。"
            f"首张到期取所属 L3 日加 {market.dte} 个自然日，补仓取同一 L3 日加 {market.add_dte} 天，休市则向前取最近交易日。每张按实际买入开盘的正股价格定行权价。"
        ),
        (
            f"- 补仓只检查最新有资格的信号仓。最早 T+{settings['min_elapsed_sessions']} 个交易日收盘，"
            f"截至{clock_description}后第 {settings['max_elapsed_calendar_days']} 个自然日（含当天）。"
            f"在窗口内首次收盘理论权利金低于原买入理论权利金的 {market.cfg['remaining_premium_fraction']:.0%} 即触发，次一交易日开盘买入一张。成交允许跨过窗口边界。"
        ),
        (
            "- 同簇尚未实际补仓时，新 L3 到来就在下一开盘买新信号仓，旧仓保留并按自己的规则卖出，补仓资格转给新仓。"
            "若新 L3 与旧仓首次符合补仓条件在同一收盘出现，新信号优先，取消旧仓的补仓机会。"
        ),
        (
            "- 同簇只实际补一张，平仓后名额仍已用。之后每个新 L3 在下一开盘先卖最早仍持有的信号仓，再买一张新信号仓，补仓合约独立持有至自身触发退出。"
            "若旧信号仓原定同一开盘卖出，只成交一次。不同簇独立。"
        ),
        (
            f"- 每张从自己的实际买入日重算 {market.hold} 个自然日。未满 {market.hold} 天要求收盘扣开平成本后净赚严格超过 {market.early_profit:.0%}，"
            f"满 {market.hold} 天起首个收盘净盈利即触发卖出。均在下一交易日开盘执行，到期仍在仓则到期日开盘卖出。"
        ),
        (
            f"- 采用与上版相同的 Black–Scholes 估值和前收盘已知的开盘波动率，开平两边每股各扣模型权利金的 {market.book_terms['slip_fraction']:.0%} 与 "
            f"{market.book_terms['slip_min']:.2f} 美元中的较大值。收益为理论合约模型估算。逐笔 CSV 另列每张实际卖出后到到期的正股高点、"
            "该时点期权估值和后续最高开盘价。盘中高点只有日期时按交易时段中点估值。[Cboe 盘中期权报价说明](https://datashop.cboe.com/option-quote-intervals)"
        ),
        "",
    ]
    path = out / "l3_cluster_calls.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
