"""No-add L3 calls held no later than the expiration open, with ex-post stock highs."""

from pathlib import Path

import pandas as pd

from .call_addon import CONTROL, OPEN_ONLY, Scenario
from .study_report import fmt, table

FIELDS = [
    "signal",
    "codes",
    "cluster",
    "status",
    "blocked_by",
    "scheduled_entry",
    "entry",
    "expiry",
    "sell_signal",
    "reason",
    "exit",
    "exit_day",
    "exit_trading_days",
    "option_roi",
    "pnl_usd",
    "strike",
    "entry_spot",
    "exit_spot",
    "entry_mid",
    "entry_debit",
    "exit_mid",
    "exit_proceeds",
    "debit_usd",
    "event_group",
    "early_exit",
    "observation",
    "peak_date",
    "peak_day",
    "peak_spot",
    "above_exit",
    "new_high_since_entry",
    "peak_stock_from_exit",
    "peak_stock_from_entry",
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


def high_quote(market, leg, day, bar):
    """Estimate the existing contract at the stock high using only prior-close volatility."""
    book = {**market.book_terms, "strikes": [leg["strike"]]}
    opening, closing = market.schedule.loc[day, ["market_open", "market_close"]]
    rv = market.frame.rv20.iat[market.days.get_loc(day) - 1]
    spot = float(bar.High)
    if spot == bar.Open:
        first = instant = last = opening
        basis = "开盘已有同价"
    elif spot == bar.Close:
        first = instant = last = closing
        basis = "收盘已有同价"
    else:
        first, last = opening, closing
        instant = opening + (closing - opening) / 2
        basis = "时刻未知，取交易时段中点"

    def value(ts):
        mid, slip = market.quote_at(book, spot, rv, leg["expiry"], ts)
        return mid, max(mid - slip, 0.0) / leg["debit"] - 1

    mid, roi = value(instant)
    bounds = [value(first)[1], value(last)[1]]
    return {
        "peak_time_basis": basis,
        "peak_iv": rv * book["factor"],
        "peak_mid": mid,
        "peak_premium_gain": mid / leg["entry_mid"] - 1,
        "peak_net_roi": roi,
        "peak_net_time_low": min(bounds),
        "peak_net_time_high": max(bounds),
    }


def post_exit(market, leg):
    """Inspect a completed exit after execution. The caller never uses this for orders."""
    entry, sell, expiry = leg["entry"], leg["exit"], leg["expiry"]
    pos = market.days.get_loc
    result = {
        "exit_day": (sell - entry).days,
        "exit_trading_days": pos(sell) - pos(entry),
        "early_exit": sell < expiry,
    }
    if market.frame.index[-1] < expiry:
        return {**result, "observation": "数据尚未覆盖到期日"}
    window = market.frame.loc[sell:expiry]
    if window[["Open", "High", "Close"]].isna().any().any():
        raise ValueError(
            f"Missing post-exit OHLC for {entry.date()} through {expiry.date()}"
        )
    high_day = window.High.idxmax()  # First occurrence when multiple sessions tie.
    high_bar = window.loc[high_day]
    high = float(high_bar.High)
    previous = market.frame.High.iloc[pos(entry) : pos(sell)]
    previous_high = (
        max(float(leg["exit_spot"]), previous.max())
        if len(previous)
        else leg["exit_spot"]
    )
    result.update(
        observation="已覆盖到期日",
        peak_date=high_day,
        peak_day=(high_day - entry).days,
        peak_spot=high,
        above_exit=high > leg["exit_spot"],
        new_high_since_entry=high > previous_high,
        peak_stock_from_exit=high / leg["exit_spot"] - 1,
        peak_stock_from_entry=high / leg["entry_spot"] - 1,
        **high_quote(market, leg, high_day, high_bar),
    )

    # The exit day's open has already passed. Include the expiration open.
    later_opens = window.Open.iloc[1:]
    if len(later_opens):
        best = later_opens.idxmax()
        book = {**market.book_terms, "strikes": [leg["strike"]]}
        spot, mid, slip = market.mark(book, pos(best), expiry, opening=True)
        result.update(
            later_open_date=best,
            later_open_day=(best - entry).days,
            later_open_spot=spot,
            later_open_stock_from_exit=spot / leg["exit_spot"] - 1,
            later_open_net_roi=max(mid - slip, 0.0) / leg["debit"] - 1,
        )
    return result


def trade_rows(market, campaigns, legs):
    legs_by_signal = {leg["signal"]: leg for leg in legs}
    rows = []
    for campaign in campaigns:
        row = {
            k: campaign.get(k)
            for k in (
                "signal",
                "codes",
                "cluster",
                "status",
                "blocked_by",
                "scheduled_entry",
                "debit_usd",
                "event_group",
            )
        }
        row["expiry"] = campaign["first_expiry"]
        leg = legs_by_signal.get(row["signal"])
        if leg:
            row.update(
                {
                    k: leg.get(k)
                    for k in (
                        "entry",
                        "sell_signal",
                        "reason",
                        "exit",
                        "pnl_usd",
                        "strike",
                        "entry_spot",
                        "exit_spot",
                        "entry_mid",
                        "exit_mid",
                    )
                }
            )
            row.update(
                option_roi=leg.get("roi"),
                entry_debit=leg["debit"],
                exit_proceeds=leg.get("proceeds"),
            )
            if leg["exit"] is not None:
                if leg["exit_session"] != "开盘":
                    raise ValueError(
                        "The open-only strategy must always close at the open"
                    )
                row.update(post_exit(market, leg))
        rows.append(row)
    frame = pd.DataFrame.from_records(rows, columns=FIELDS)
    for col in ("exit_day", "exit_trading_days", "peak_day", "later_open_day"):
        frame[col] = frame[col].astype("Int64")
    return frame


def _date(value):
    return "—" if pd.isna(value) else str(pd.Timestamp(value).date())


def _day(value):
    return "—" if pd.isna(value) else f"D{int(value)}"


def _pct(value):
    return "—" if pd.isna(value) else f"{value:+.1%}"


def _summary(groups):
    closed = [g for g in groups if g["status"] == "已平仓"]
    roi = pd.Series([g["roi"] for g in closed], dtype=float)
    up, down = roi[roi > 0], roi[roi < 0]
    payoff = up.mean() / -down.mean() if len(up) and len(down) else float("nan")
    paid = sum(g["debit_usd"] for g in closed)
    pnl = sum(g["pnl_usd"] for g in closed)
    return [
        len(roi),
        len(up),
        fmt((roi > 0).mean(), True),
        _pct(roi.mean()),
        _pct(roi.median()),
        fmt(payoff),
        fmt(pnl),
        _pct(pnl / paid if paid else float("nan")),
    ]


def write_open_call_study(market, signals, calendar, output_dir, source, cfg):
    start = min(p["start"] for p in cfg["backtest"]["periods"])
    sample = market.frame.loc[start:]
    if sample.empty:
        raise ValueError("No sessions in the requested evaluation period")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    active, legs = market.run(signals, OPEN_ONLY, calendar)
    old, _ = market.run(signals, Scenario(CONTROL, add=False), calendar)
    rows = trade_rows(market, active, legs)
    rows.to_csv(
        out / "l3_open_exits.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.12g",
        date_format="%Y-%m-%d",
    )
    closed = rows[rows.status.eq("已平仓")]
    complete = closed[closed.observation.eq("已覆盖到期日")]
    early = complete[complete.early_exit.eq(True)]
    later_better = early.later_open_stock_from_exit.gt(0).sum()
    later_profitable = early.later_open_net_roi.gt(early.option_roi).sum()
    criteria = cfg["path_study"]["success"]
    test = pd.Timestamp(cfg["backtest"]["study"]["test_start"])
    valid = [g for g in active if g["status"] == "已平仓"]
    recent = [g for g in valid if g["signal"] >= test]
    without_best = list(valid)
    if without_best:
        without_best.remove(max(valid, key=lambda g: g["roi"]))
    lines = [
        "# MRNA 不补仓看涨期权 · 到期日开盘平仓",
        "",
        f"回测窗口为 {sample.index[0].date()} 至 {market.frame.index[-1].date()}（美东）。正股日线来自{source}。",
        "每笔一张 call，买入日记作 D0，表里的 D 为自买入起经过的自然日。逐笔 CSV 另列交易日数、两端开盘的股价、行权价和扣费前后的估值。",
        "",
        "[下载逐笔交易与后续高点](l3_open_exits.csv)",
        "",
        "## 预设评价标准",
        "",
        (
            f"沿用既有标准。扣成本后平均每单位投入的净收益须大于零，{test.year} 年起的验证期胜率至少 "
            f"{criteria['min_oos_win']:.0%}、盈亏比至少 {criteria['min_oos_ratio']:.1f}，剔除财报和配置事件后平均净收益仍须大于零。"
            "2026 年 12 月之前的数据已经用于研究，最终验证以模拟盘为准。"
        ),
        "",
        "## 模拟成交",
        "",
        *table(
            [
                "版本",
                "平仓数",
                "盈利数",
                "胜率",
                "平均净收益",
                "中位数",
                "盈亏比",
                "净盈亏 $",
                "净盈亏 / 累计投入",
            ],
            [
                ["到期日开盘", *_summary(active)],
                ["上版到期收盘结算", *_summary(old)],
                [
                    f"{test.year} 年以来·到期日开盘",
                    *_summary(recent),
                ],
                [
                    f"{test.year} 年以来·剔除事件",
                    *_summary([g for g in recent if g["event_group"] == "无事件"]),
                ],
                ["去掉净收益率最大的一笔", *_summary(without_best)],
            ],
        ),
        f"共 {len(active)} 个可推送 L3，{len(closed)} 笔已平仓，{int(rows.status.eq('同簇跳过').sum())} 个同簇信号跳过。收益均以各笔实际投入为分母。盈亏比为盈利笔的平均收益率除以亏损笔平均收益率的绝对值。",
        "",
        *table(
            [
                "L3 信号日",
                "买入日",
                "到期日",
                "卖出依据",
                "实际平仓日",
                "平仓日序",
                "正股卖出开盘价 $",
                "期权净收益",
                "净盈亏 $",
            ],
            [
                [
                    _date(t.signal),
                    _date(t.entry),
                    _date(t.expiry),
                    t.reason if pd.notna(t.reason) else t.status,
                    _date(t.exit),
                    _day(t.exit_day),
                    fmt(t.exit_spot) if pd.notna(t.exit_spot) else "—",
                    _pct(t.option_roi),
                    fmt(t.pnl_usd) if pd.notna(t.pnl_usd) else "—",
                ]
                for t in rows.itertuples()
            ],
        ),
        "## 卖出开盘至到期收盘的正股最高价",
        "",
        (
            f"在到期日前已卖出且观察完整的 {len(early)} 笔中，{int(early.above_exit.sum())} 笔随后高于卖出开盘价，"
            f"{int(early.new_high_since_entry.sum())} 笔超过从买入开盘到卖出开盘之间的所有已知股价。到期日开盘卖出的交易另标为“仅到期当天”。"
        ),
        "",
        *table(
            [
                "L3 信号日",
                "观察窗口",
                "最高价日期",
                "买入后",
                "正股最高价 $",
                "较卖出开盘",
                "较买入开盘",
                "突破持仓期前高",
                "高点期权权利金涨幅",
                "高点期权净收益",
                "固定 IV 的时刻敏感范围（净）",
            ],
            [
                [
                    _date(t.signal),
                    "提前平仓" if t.early_exit else "仅到期当天",
                    _date(t.peak_date),
                    _day(t.peak_day),
                    fmt(t.peak_spot),
                    _pct(t.peak_stock_from_exit),
                    _pct(t.peak_stock_from_entry),
                    "是" if t.new_high_since_entry else "否",
                    _pct(t.peak_premium_gain),
                    _pct(t.peak_net_roi),
                    f"{_pct(t.peak_net_time_low)} 至 {_pct(t.peak_net_time_high)}",
                ]
                for t in complete.itertuples()
            ],
        ),
        (
            "两列正股涨幅分别以平仓开盘价和买入开盘价为分母。“突破持仓期前高”采用严格大于，比较基准含平仓当天的开盘价。"
            "观察包含卖出当天的常规时段以及到期日全天，同一最高价多次出现时列首次日期。尚未走完窗口的交易待到期后统计。"
        ),
        "",
        "## 只在开盘卖出的对照",
        "",
        (
            f"在上述 {len(early)} 笔提前平仓中，{later_better} 笔在后续交易日出现更高的开盘价，"
            f"{later_profitable} 笔在该开盘卖出原合约的估算净收益高于实际策略平仓收益。"
        ),
        "",
        *table(
            [
                "L3 信号日",
                "后续最高开盘日",
                "买入后",
                "开盘价 $",
                "较实际卖出开盘",
                "该开盘期权净收益",
                "实际平仓净收益",
            ],
            [
                [
                    _date(t.signal),
                    _date(t.later_open_date),
                    _day(t.later_open_day),
                    fmt(t.later_open_spot),
                    _pct(t.later_open_stock_from_exit),
                    _pct(t.later_open_net_roi),
                    _pct(t.option_roi),
                ]
                for t in early.itertuples()
            ],
        ),
        (
            "这个对照从实际卖出的下一个交易日开盘起，到到期日开盘止，按正股开盘价取最高的一天。"
            "两张高点表均为事后观察，实际卖单只根据到期日及当时已知的信号决定。"
        ),
        "",
        "## 执行与估值口径",
        "",
        (
            f"- L3 收盘确认后，次一交易日开盘买一张 call，理论行权价为正股开盘价 × {1 + market.cfg['otm_fraction']:g}。"
            f"目标到期日为最初 L3 日加 {market.dte} 个自然日，休市则向前取最近交易日。沿用已有信号簇，同次开盘先平后开。"
        ),
        (
            f"- 每个交易日收盘判断。买入未满 {market.hold} 天要求扣成本后净赚严格超过 {market.early_profit:.0%}，"
            f"满 {market.hold} 天起首次净盈利即触发，均在下一交易日开盘卖出。仍在仓中的合约到期日开盘按剩余交易时数估值并平仓。"
            "若前一交易日已触发止盈而成交恰在到期日开盘，卖出依据保留该次止盈信号。"
        ),
        (
            f"- Black–Scholes 模型使用 {cfg['backtest']['study']['volatility_window']} 个交易日的年化实际波动率 × {market.book_terms['factor']:g}。"
            f"开、平各扣每股 max(模型权利金 × {market.book_terms['slip_fraction']:.0%}, ${market.book_terms['slip_min']:.2f})，最低净回收为零。"
            "一张合约对应 100 股。每日开盘只用前一个收盘已知的波动率，收盘信号用当日已知波动率。"
        ),
        (
            "- 若最高价等于开盘或收盘价，就使用能确定的对应时刻（两者相同时优先开盘）。其余最高价只有日期可知，"
            "用当日实际交易时段的中点估值，并以同一正股高点和前收盘已知的波动率在开、收盘时刻各估一次。表中范围只反映时刻差异。"
        ),
        (
            "- 权利金涨幅 = 高点模型中间价 / 买入模型中间价 − 1。高点净收益 = 扣平仓滑点后可回收金额 / 含开仓滑点的买入支出 − 1。"
            "股价高点由正股日线观测，期权结果使用理论合约和模型。核实历史可成交价需要对应挂牌合约的盘中买卖报价。[Cboe 历史期权报价](https://datashop.cboe.com/option-quote-intervals)"
        ),
        "",
    ]
    path = out / "l3_open_exits.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
