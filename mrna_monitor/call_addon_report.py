"""Reports for the next-open, one-additional-call L3 event study."""

from pathlib import Path

import pandas as pd

from .call_addon import CONTROL, PRIMARY, SCENARIOS, CallAddonReplay
from .cluster_call_report import write_cluster_study
from .earnings import EventCalendar, verified_release_dates
from .open_calls import write_open_call_study
from .path_grid import clustered_stream
from .short_puts import chart_signals
from .study_report import fmt, table
from .timed_call_report import write_timed_call_study

TRADE_COLUMNS = [
    "scenario",
    "signal",
    "codes",
    "cluster",
    "scheduled_entry",
    "first_expiry",
    "extra_expiry",
    "full_window",
    "status",
    "blocked_by",
    "added",
    "add_trigger",
    "exit",
    "debit_usd",
    "realized_usd",
    "pnl_usd",
    "roi",
    "event_group",
    "events",
]
LEG_COLUMNS = [
    "scenario",
    "signal",
    "cluster",
    "leg",
    "buy_signal",
    "scheduled_buy",
    "entry",
    "entry_spot",
    "strike",
    "entry_iv",
    "entry_mid",
    "entry_slip",
    "debit",
    "regular_from",
    "expiry",
    "drop_date",
    "drop_mid",
    "drop_mid_fraction",
    "drop_net_roi",
    "sell_signal",
    "signal_roi",
    "scheduled_sell",
    "exit",
    "exit_session",
    "exit_spot",
    "exit_mid",
    "exit_slip",
    "proceeds",
    "pnl_usd",
    "roi",
    "reason",
    "status",
    "last_mark",
    "mark_roi",
]
SUMMARY_HEADERS = [
    "口径",
    "组合数",
    "实际补仓",
    "盈利数",
    "胜率",
    "平均净收益",
    "中位数",
    "盈亏比",
]
CASH_HEADERS = ["口径", "组合数", "累计投入 $", "累计净盈亏 $", "净盈亏 / 累计投入"]


def day_text(value):
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def percent(value):
    return "—" if pd.isna(value) else f"{value:+.1%}"


def score(rows):
    v = rows.roi.astype(float)
    winners, losers = v[v > 0], v[v < 0]
    ratio = (
        winners.mean() / -losers.mean()
        if len(winners) and len(losers)
        else float("nan")
    )
    return [
        len(rows),
        int(rows.added.sum()),
        len(winners),
        fmt((v > 0).mean(), True),
        percent(v.mean()),
        percent(v.median()),
        fmt(ratio),
    ]


def cash_stats(rows):
    debit, pnl = rows.debit_usd.sum(), rows.pnl_usd.sum()
    return [
        len(rows),
        fmt(debit),
        fmt(pnl),
        percent(pnl / debit if debit else float("nan")),
    ]


def write_call_addon_study(frame, events, cfg, output_dir, source, *, open_only=False, cluster_only=False):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = sorted((e for e in events if e["level"] == 3), key=lambda e: e["date"])
    if len({e["date"] for e in raw}) != len(raw):
        raise ValueError("Expected one L3 candidate per session")
    visible = chart_signals(frame, raw, cfg)
    market = CallAddonReplay(frame, cfg)
    calendar = EventCalendar(cfg["path_study"], verified_release_dates(cfg))
    if open_only:
        return write_open_call_study(market, visible, calendar, out, source, cfg)
    clusters = {
        str(frame.index[i].date()): c
        for i, c in clustered_stream(
            frame.index, raw, cfg["backtest"]["study"]["cluster_gap"]
        )
    }
    candidates = [{**e, "cluster": clusters[e["date"]]} for e in raw]
    timed_report = write_timed_call_study(market, candidates, calendar, out, source, cfg)
    write_cluster_study(market, candidates, visible, calendar, out, source, cfg)
    if cluster_only:
        return timed_report
    write_open_call_study(market, visible, calendar, out, source, cfg)
    campaigns, fills = [], []
    for case in SCENARIOS:
        c, f = market.run(candidates if case.raw else visible, case, calendar)
        campaigns.extend(c)
        fills.extend(f)
    trades = pd.DataFrame.from_records(campaigns, columns=TRADE_COLUMNS)
    legs = pd.DataFrame.from_records(fills, columns=LEG_COLUMNS)
    for df, name in [(trades, "l3_addon_trades.csv"), (legs, "l3_addon_legs.csv")]:
        df.to_csv(
            out / name,
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
            date_format="%Y-%m-%d",
        )

    closed = trades[trades.status.eq("已平仓")]
    add, control = [
        r.set_index("signal", drop=False)
        for r in (
            closed[closed.scenario.eq(PRIMARY)],
            closed[closed.scenario.eq(CONTROL)],
        )
    ]
    add_legs = legs[legs.scenario.eq(PRIMARY)]
    actual = trades[trades.scenario.eq(PRIMARY)]
    both = add.index.intersection(control.index)
    extra_legs = add_legs[add_legs.leg.eq("补仓") & add_legs.status.eq("已平仓")]
    eval_start = min(period["start"] for period in cfg["backtest"]["periods"])
    sample = frame.loc[eval_start:]
    if sample.empty:
        raise ValueError("No sessions in the requested evaluation period")
    p = cfg["path_study"]
    b = cfg["backtest"]["study"]
    start = pd.Timestamp(b["test_start"])
    add_oos, control_oos = add[add.index >= start], control[control.index >= start]
    lines = [
        "# MRNA L3 虚值看涨期权的次日开盘卖出与延期补仓",
        "",
        (
            f"按现行 L3 推送条件回放 {sample.index[0].date()} 至 {frame.index[-1].date()}。"
            f"正股日线取自{source}。共 {len(raw)} 个符合公式和趋势门槛的候选日，其中 {len(visible)} 个可推送，"
            f"来自 {len({e['cluster'] for e in visible})} 个信号簇。各情形独立按实际成交占用和释放本簇。"
        ),
        "",
        "当前不补仓规则要求到期日开盘平仓。下面的补仓对照沿用原先的到期收盘结算。[查看新版不补仓逐笔结果](l3_open_exits.md)",
        "",
        "[每个信号和持仓组合](l3_addon_trades.csv) · [每张合约的决策日、成交日和现金流](l3_addon_legs.csv)",
        "",
        "## 预设验收标准",
        "",
        (
            f"沿用已有路径回测标准。从 {start.year} 年起，扣成本后组合平均收益必须为正，胜率至少 {p['success']['min_oos_win']:.0%}，"
            f"盈亏比至少 {p['success']['min_oos_ratio']:.1f}，剔除财报和配置事件后平均收益仍须为正。"
            "2026 年 12 月之前的行情已经用于研究，最终验证以新信号的模拟盘为准。"
        ),
        "",
        "## 一张首仓与最多一张补仓",
        "",
    ]
    samples = [
        ("补仓", add),
        ("不补仓", control),
        (f"{start.year} 年以来·补仓", add_oos),
        (f"{start.year} 年以来·不补仓", control_oos),
        (
            f"{start.year} 年以来·补仓·剔除事件",
            add_oos[add_oos.event_group.eq("无事件")],
        ),
        (
            f"{start.year} 年以来·不补仓·剔除事件",
            control_oos[control_oos.event_group.eq("无事件")],
        ),
        ("完整四周观察窗·补仓", add[add.full_window.eq(True)]),
        ("完整四周观察窗·不补仓", control[control.full_window.eq(True)]),
    ]
    lines += table(SUMMARY_HEADERS, [[name, *score(g)] for name, g in samples])
    lines += [
        (
            "每个信号组合的收益率等于两张合约的净盈亏总和除以实际支付的全部权利金及开仓成本。"
            "平均值对每个组合等权，盈亏比为盈利组合平均收益率除以亏损组合平均收益率的绝对值。"
            "主表按实际已全部平仓的组合统计，未成交或仍持仓的信号在逐笔表显示。"
            "完整四周一行另要求理论补仓合约的最晚到期日已过去或当日已经收盘，两策略按同一截止条件筛选。"
        ),
        "",
        *table(CASH_HEADERS, [[name, *cash_stats(g)] for name, g in samples[:4]]),
        "美元核算每次实际买一张，每张对应 100 股。累计投入是历次买入支出之和，收益率均为持仓期间数值。",
        "",
        "## 补仓合约自身与同簇入场机会",
        "",
    ]
    add_cash = sum(100 * x for x in extra_legs.debit)
    add_pnl = extra_legs.pnl_usd.sum()
    lines += [
        (
            f"两策略均已完成的信号有 {len(both)} 个。在这些共同信号上，补仓版合计净盈亏 {fmt(add.loc[both].pnl_usd.sum())} 美元，"
            f"不补仓为 {fmt(control.loc[both].pnl_usd.sum())} 美元，差额 {fmt(add.loc[both].pnl_usd.sum() - control.loc[both].pnl_usd.sum())} 美元。"
        ),
        f"已平的补仓合约共 {len(extra_legs)} 张，总投入 {fmt(add_cash)} 美元，净盈亏 {fmt(add_pnl)} 美元。",
        "",
    ]
    details = []
    for r in extra_legs.itertuples():
        base = add_legs[add_legs.signal.eq(r.signal) & add_legs.leg.eq("首张")].iloc[0]
        details.append(
            [
                day_text(r.signal),
                day_text(r.buy_signal),
                fmt(base.drop_mid_fraction, True),
                day_text(r.entry),
                fmt(r.strike),
                day_text(r.expiry),
                day_text(r.sell_signal),
                day_text(r.exit),
                percent(r.roi),
                fmt(r.pnl_usd),
                percent(add.at[r.signal, "roi"]) if r.signal in add.index else "持仓中",
            ]
        )
    lines += table(
        [
            "L3",
            "触发补仓",
            "首张剩余权利金",
            "补仓买入",
            "行权价 $",
            "到期",
            "发出卖出信号",
            "实际平仓",
            "补仓净收益",
            "补仓盈亏 $",
            "整个组合",
        ],
        details,
    )
    blocked = []
    for name in (PRIMARY, CONTROL):
        alternate = control if name == PRIMARY else add
        for r in trades[
            trades.scenario.eq(name) & trades.status.eq("同簇跳过")
        ].itertuples():
            blocked.append(
                [
                    name,
                    day_text(r.signal),
                    day_text(r.blocked_by),
                    day_text(r.scheduled_entry),
                    fmt(alternate.at[r.signal, "pnl_usd"])
                    if r.signal in alternate.index
                    else "—",
                ]
            )
    if blocked:
        lines += table(
            [
                "策略",
                "跳过的 L3",
                "占用本簇的旧 L3",
                "原定入场日",
                "另一策略在该信号上的净盈亏 $",
            ],
            blocked,
        )

    lines += ["## 所有可推送 L3 的对照", ""]
    alt_by_day = trades[trades.scenario.eq(CONTROL)].set_index("signal")
    rows = []
    for r in actual.itertuples():
        other = alt_by_day.loc[r.signal]
        rows.append(
            [
                day_text(r.signal),
                r.codes,
                day_text(r.scheduled_entry),
                r.status,
                day_text(r.add_trigger),
                day_text(r.exit),
                fmt(r.debit_usd),
                percent(r.roi),
                percent(other.roi) if other["status"] == "已平仓" else other["status"],
            ]
        )
    lines += table(
        [
            "信号日",
            "代码",
            "计划首仓日",
            "补仓版状态",
            "触发补仓日",
            "全部平仓日",
            "实际投入 $",
            "补仓版收益",
            "不补仓版收益",
        ],
        rows,
    )
    gaps = add_legs[add_legs.sell_signal.notna() & add_legs.exit_session.eq("开盘")]
    losses = gaps[gaps.roi.lt(0)]
    lines += [
        f"补仓版共有 {len(gaps)} 张合约因收盘达到盈利门槛而在次一交易日开盘卖出，其中 {len(losses)} 张实际净亏损。",
        "",
    ]
    if not losses.empty:
        lines += table(
            ["原 L3", "合约", "判断日", "判断时净收益", "卖出日", "成交后净收益"],
            [
                [
                    day_text(r.signal),
                    r.leg,
                    day_text(r.sell_signal),
                    percent(r.signal_roi),
                    day_text(r.exit),
                    percent(r.roi),
                ]
                for r in losses.itertuples()
            ],
        )
    lines += [
        "## 到期日、触发口径与信号来源对照",
        "",
        *table(
            SUMMARY_HEADERS,
            [[s.name, *score(closed[closed.scenario.eq(s.name)])] for s in SCENARIOS],
        ),
        (
            "首张从买入日起算的对照只调整首张期限，补仓合约仍以最初 L3 为锚。周五对照取最接近两个目标日期的名义周五。"
            "全部公式候选的对照让新策略自己决定哪些 L3 可以入场，可检验旧推送系统筛选的影响。"
        ),
        "",
        "## 复现口径",
        "",
        f"- 主情形从初始 L3 日起加 {market.dte} 和 {market.add_dte} 个自然日，遇休市退到前一交易日收盘。两张合约各自买入时按当时开盘股价 × {1 + market.cfg['otm_fraction']:g} 固定行权价。",
        f"- 只检查首张在买入满 {market.cfg['add_from_day']} 天且未满 {market.hold} 天的交易日收盘。第一次理论权利金严格低于该张买入时理论权利金的 {market.cfg['remaining_premium_fraction']:.0%}，次一交易日开盘另买一张，保留首张。净回收对照把比较口径改为扣卖出成本后的回收与含买入成本初始支出的比值。",
        f"- 止盈时钟从每张合约各自实际开盘买入日计。未满 {market.hold} 天要求收盘净回收严格超过该张含成本投入的 {1 + market.early_profit:g} 倍。满 {market.hold} 天起严格大于投入即可。触发后无论隔夜涨跌都在下一交易日开盘卖出。到期仍持有则按到期收盘内在价值结算。",
        "- 同簇再次开仓前，首张和任何补仓合约均须实际退出。若卖单与新买单都排到同一次开盘，模拟先完成卖出。其他簇独立记账。",
        f"- 日线为实际正股 OHLCV。Black–Scholes 估值使用 {b['volatility_window']} 日年化实际波动率 × {p['primary_iv']:g}、无股息和年利率 {b['annual_rate']:.1%}。开盘只用前一收盘已知的波动率，收盘用当日更新值，距到期的时间按交易所开收盘时刻精确到小时，包括提前收市。",
        f"- 买入和卖出各扣每股理论权利金的 {p['slip_fraction']:.0%} 与 {p['slip_min']:.2f} 美元中的较大值，净回收最低为零。组合收益对每个信号汇总，各张合约以一张合约的美国标准乘数 100 计算。未验证历史挂牌行权价、买卖报价及实际成交。[Cboe 历史期权报价字段](https://datashop.cboe.com/option-eod-summary)",
        "- 事件按入场至最后一次退出的日期标记，日粒度包含首尾。",
        "",
    ]
    path = out / "l3_call_addon.md"
    path.write_text("\n".join(lines), encoding="utf8")
    return path
