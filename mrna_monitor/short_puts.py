"""Paired event study of short-dated long puts on confirmed L2 closes."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .paper import mark_positions, prepare_entry
from .path_grid import clustered_stream
from .path_options import expiry_session, quote
from .runtime import _market_schedule
from .signals import regime_filter_status
from .study_report import fmt, table

NEXT_OPEN = "次日开盘"
SIGNAL_CLOSE = "信号日收盘"
EXACT = "目标到期日"
WEEKLY = "邻近周五"


def put_expiry(entry, dte, weekly=False):
    return pd.Timestamp(expiry_session(entry.date().isoformat(), dte, nearest_friday=weekly))



def simulate_put(
    frame, signal_index, otm, config, *, next_open=True, weekly=False, iv_factor=None
):
    study = config["backtest"]["study"]
    strategy = config["backtest"]["two_week_put"]
    pricing = config["path_study"]
    factor = pricing["primary_iv"] if iv_factor is None else iv_factor
    entry_index = signal_index + int(next_open)
    trade = {
        "timing": NEXT_OPEN if next_open else SIGNAL_CLOSE,
        "expiry_rule": WEEKLY if weekly else EXACT,
        "iv_factor": factor,
        "otm": otm,
        "entry": None,
        "spot": None,
        "strike": None,
        "entry_iv": None,
        "expiry": None,
        "premium": None,
        "entry_cost": None,
        "debit": None,
        "eligible_from": None,
        "first_check": None,
        "first_roi": None,
        "exit": None,
        "exit_spot": None,
        "exit_mid": None,
        "exit_cost": None,
        "net_proceeds": None,
        "roi": None,
        "pnl_usd": None,
        "reason": "等待入场",
        "mature": False,
    }
    if entry_index >= len(frame):
        return trade
    entry = frame.index[entry_index]
    spot = float(frame["Open" if next_open else "Close"].iat[entry_index])
    # At the next open only the signal close's volatility has been observed.
    rv = frame["rv20"].iat[signal_index]
    if not np.isfinite(rv) or rv <= 0:
        raise ValueError(f"Invalid trailing entry volatility on {entry.date()}")
    strike = spot * (1 - otm)
    expiry = put_expiry(entry, strategy["dte_days"], weekly)
    first = entry + pd.Timedelta(days=strategy["min_hold_days"])
    if first > expiry:
        raise ValueError("The first exit check falls after expiry")
    book = {
        "strikes": [strike],
        "sign": -1,
        "rate": study["annual_rate"],
        "factor": factor,
        "slip_fraction": pricing["slip_fraction"],
        "slip_min": pricing["slip_min"],
    }
    premium, cost = quote(book, spot, rv, (expiry - entry).days)
    debit = premium + cost
    trade.update(
        entry=entry.date().isoformat(),
        spot=spot,
        strike=strike,
        entry_iv=rv * factor,
        expiry=expiry.date().isoformat(),
        premium=premium,
        entry_cost=cost,
        debit=debit,
        eligible_from=first.date().isoformat(),
        mature=expiry <= frame.index[-1],
        reason="未平仓",
    )
    # .loc includes expiry and starts on the next exchange session if first is a holiday.
    for day, bar in frame.loc[first:expiry, ["Close", "rv20"]].iterrows():
        mid, slip = quote(book, bar.Close, bar.rv20, (expiry - day).days)
        proceeds = max(0.0, mid - slip)
        profit = proceeds - debit
        is_first = trade["first_check"] is None
        if is_first:
            trade.update(first_check=day.date().isoformat(), first_roi=profit / debit)
        if profit > 0 or day == expiry:
            if day == expiry:
                reason = "到期结算"
            else:
                reason = "首检盈利" if is_first else "随后转盈"
            trade.update(
                exit=day.date().isoformat(),
                exit_spot=float(bar.Close),
                exit_mid=mid,
                exit_cost=mid - proceeds,
                net_proceeds=proceeds,
                roi=profit / debit,
                pnl_usd=100 * profit,
                reason=reason,
            )
            break
    if trade["mature"] and trade["exit"] is None:
        raise ValueError(f"Missing expiry session {expiry.date()}")
    return trade


def chart_signals(frame, events, config):
    """Replay the live publication gates; historical markers are not delivered messages."""
    calendar = _market_schedule(config, frame.index[0].date(), frame.index[-1].date())
    if not frame.index.equals(pd.DatetimeIndex(calendar.index)):
        missing = calendar.index.difference(frame.index)
        extra = frame.index.difference(calendar.index)
        raise ValueError(
            f"Daily sessions do not match exchange calendar. Missing: {list(missing[:5])}; extra: {list(extra[:5])}"
        )
    result = []
    paper_state = {}
    for event in events:
        day = event["date"]
        if event["level"] == 2:
            passed, _ = regime_filter_status(frame.loc[day], config)
            result.append(dict(event, screen=passed))
        elif event["level"] == 3:
            as_of = frame.loc[:day]
            mark_positions(paper_state, as_of)
            if prepare_entry(paper_state, as_of, event["signals"], config):
                result.append(dict(event, screen=None, cluster=paper_state["paper_cluster"]))
    return result


def build_put_trades(frame, signals, config):
    cfg = config["path_study"]
    args = config["backtest"]["two_week_put"]
    options = [
        (True, False, factor)
        for factor in dict.fromkeys([cfg["primary_iv"], *cfg["grid"]["iv_factors"]])
    ]
    options += [(False, False, cfg["primary_iv"]), (True, True, cfg["primary_iv"])]
    l2 = [s for s in signals if s["level"] == 2]
    by_date = {s["date"]: s for s in l2}
    if len(by_date) != len(l2):
        raise ValueError("Expected one combined L2 observation per session")
    rows = []
    for i, cluster in clustered_stream(
        frame.index, l2, config["backtest"]["study"]["cluster_gap"]
    ):
        day = frame.index[i].date().isoformat()
        s = by_date[day]
        for next_open, weekly, iv in options:
            for otm in args["otm_fractions"]:
                result = simulate_put(
                    frame,
                    i,
                    otm,
                    config,
                    next_open=next_open,
                    weekly=weekly,
                    iv_factor=iv,
                )
                rows.append(
                    {
                        "signal": day,
                        "codes": ",".join(s["signals"]),
                        "screen": s["screen"],
                        "cluster": cluster,
                        "signal_close": s["price"],
                        **result,
                    }
                )
    columns = [
        "signal",
        "codes",
        "screen",
        "cluster",
        "signal_close",
        "timing",
        "expiry_rule",
        "iv_factor",
        "otm",
        "entry",
        "spot",
        "strike",
        "entry_iv",
        "expiry",
        "premium",
        "entry_cost",
        "debit",
        "eligible_from",
        "first_check",
        "first_roi",
        "exit",
        "exit_spot",
        "exit_mid",
        "exit_cost",
        "net_proceeds",
        "roi",
        "pnl_usd",
        "reason",
        "mature",
    ]
    return pd.DataFrame.from_records(rows, columns=columns)


def statistics(rows):
    # Count wins and losses only for cohorts whose scheduled expiry is observable.
    closed = rows.loc[rows["mature"]]
    pnl = closed["pnl_usd"].astype(float)
    roi = closed["roi"].astype(float)

    def payoff(values):
        win, loss = values[values > 0], values[values < 0]
        return win.mean() / -loss.mean() if len(win) and len(loss) else np.nan

    return [
        len(closed),
        (roi > 0).sum(),
        fmt((roi > 0).mean(), True),
        fmt(payoff(roi)),
        fmt(payoff(pnl)),
        fmt(roi.mean(), True),
    ]


STATS_HEADERS = [
    "完整样本",
    "盈利笔数",
    "胜率",
    "盈亏比（等权利金）",
    "盈亏比（每笔一张）",
    "平均净收益率",
]


def summary_lines(samples, strikes):
    rows = []
    for label, sample in samples:
        for otm in strikes:
            name = "平值" if otm == 0 else f"虚值 {otm:.0%}"
            rows.append([label, name, *statistics(sample.loc[sample["otm"] == otm])])
    return table(["样本", "看跌期权", *STATS_HEADERS], rows)


def write_short_put_study(frame, events, config, output_dir, source, recent_png=None):
    from .signal_charts import write_charts

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    first = min(p["start"] for p in config["backtest"]["periods"])
    sample = frame.loc[first:]
    if sample.empty:
        raise ValueError("No sessions in the configured evaluation period")
    signals = chart_signals(frame, events, config)
    strategy = config["backtest"]["two_week_put"]
    dte, hold, strikes = (
        strategy["dte_days"],
        strategy["min_hold_days"],
        strategy["otm_fractions"],
    )
    trades = build_put_trades(frame, signals, config)
    factor = config["path_study"]["primary_iv"]
    exact = trades[trades["expiry_rule"].eq(EXACT)]
    primary = exact[exact["timing"].eq(NEXT_OPEN) & exact["iv_factor"].eq(factor)]
    trades.to_csv(
        output_dir / "l2_put_trades.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.10g",
    )
    recent_png = Path(recent_png) if recent_png else output_dir / "l2_recent.png"
    write_charts(sample, signals, primary, output_dir / "mrna_signals.html", recent_png)
    asof = sample.index[-1].date().isoformat()
    lines = [
        f"# MRNA 看跌期权回测 · {dte} 天到期",
        "",
        (
            f"信号区间 **{sample.index[0].date()} 至 {asof}**。正股日线采用{source}，"
            f"指标热身从 {frame.index[0].date()} 开始。按当前规则回放收盘确认的 L2，参考筛选通过与未通过均纳入。"
        ),
        "",
        "[全历史交互 K 线](mrna_signals.html) · [逐笔成交表](l2_put_trades.csv)",
        "",
    ]
    if not trades.empty:
        one = primary[primary["otm"] == strikes[0]]
        lines += [
            "## 不同行权价的结果",
            "",
            (
                f"{len(one)} 个 L2 信号日，{one['cluster'].nunique()} 个信号簇。"
                f"其中 {int(one['mature'].sum())} 个信号已走完整个到期观察窗。"
                "同一天有多个 T 信号按一次入场计算，不同日期的持仓可以重叠。"
            ),
            "",
            *summary_lines(
                [
                    ("全部 L2", primary),
                    ("每簇首日", primary[primary.signal == primary.cluster]),
                ],
                strikes,
            ),
            (
                "等权利金盈亏比是盈利单的平均净收益率除以亏损单平均净收益率的绝对值，与项目此前的报告口径一致。"
                "每笔一张按每份 100 股的美元净盈亏计算相同的比值。平均净收益率对每笔等权，零收益计入样本但不计胜场。"
                "分母为空或没有盈利样本时用「—」表示。"
            ),
            "",
            "## 按信号日期与参考筛选拆分",
            "",
        ]
        subsets = []
        for period in config["backtest"]["periods"]:
            end = asof if period["end"] == "latest" else period["end"]
            subsets.append(
                (period["name"], primary[primary.signal.between(period["start"], end)])
            )
        subsets += [
            ("通过参考筛选", primary[primary.screen]),
            ("未通过参考筛选", primary[~primary.screen]),
        ]
        lines += summary_lines(subsets, strikes)
        lines += [f"## 持有满 {hold} 个自然日后的平仓路径", ""]
        exits = []
        for otm in strikes:
            group = primary[primary.otm.eq(otm) & primary.mature]
            expires = group.reason.eq("到期结算")
            exits.append(
                [
                    "平值" if otm == 0 else f"虚值 {otm:.0%}",
                    len(group),
                    group.reason.eq("首检盈利").sum(),
                    group.reason.eq("随后转盈").sum(),
                    (expires & group.roi.gt(0)).sum(),
                    (expires & group.roi.le(0)).sum(),
                    (expires & group.net_proceeds.eq(0)).sum(),
                ]
            )
        lines += table(
            [
                "合约",
                "完整样本",
                "首检即平",
                "后来转盈提前平",
                "到期盈利",
                "到期持平或亏损",
                "其中净回收为零",
            ],
            exits,
        )
        variants = [
            (f"信号收盘入场 · 理论 {dte} 日", exact[exact.timing == SIGNAL_CLOSE]),
            ("次日开盘 · 邻近周五到期", trades[trades.expiry_rule == WEEKLY]),
        ]
        variants += [
            (
                f"次日开盘 · 理论 {dte} 日 · IV ×{iv:g}",
                exact[exact.timing.eq(NEXT_OPEN) & exact.iv_factor.eq(iv)],
            )
            for iv in config["path_study"]["grid"]["iv_factors"]
        ]
        lines += [
            "## 成交时点、到期日与波动率对照",
            "",
            *summary_lines(variants, strikes),
        ]
    else:
        lines += ["该区间没有收盘确认的 L2。", ""]
    recent_rel = Path(os.path.relpath(recent_png, output_dir)).as_posix()
    lines += [
        "## 近期 K 线",
        "",
        f"![最近交易日及 L2、L3 标记]({recent_rel})",
        "",
        (
            "交互图默认显示最近 60 个交易日。选择信号日期可跳到前 25、后 20 个交易日，"
            "选中的信号日有浅色底纹，选择 L2 时图上方同时列出买入日和各行权价的平仓日、净收益率。"
            "悬停查看价格、日期与信号编号。L3 标记按当前 SMA200、同簇持仓和合约可用条件回放，"
            "包含部署前的历史推演。L3 只用于图示。"
        ),
        "",
        "## 成交与估值假设",
        "",
        (
            "- 主结果在 L2 确认后的下一交易日开盘买入。行权价等于开仓股价 ×（1 − 虚值比例），平值对应 0%。"
            "行权价连续取值，持有期间固定。信号日收盘入场的对照需要假设能按产生信号的同一收盘成交。"
        ),
        (
            f"- 主结果从入场日起计 {dte} 个自然日，到期日休市则提前至前一交易日。周五对照选最接近入场后第 {dte} 天的名义周五，"
            "遇休市同样提前。未核验每个历史行权价及到期日的实际挂牌情况。"
        ),
        (
            f"- 首次检查是买入满 {hold} 个自然日的首个交易日收盘。当日扣成本后严格盈利即平仓。"
            "若未盈利，随后每个交易日收盘重复检查。到期按内在价值强制结算。"
            "按收盘估值即能成交是模型假设，无法捕捉收盘附近的买卖价差变化。"
        ),
        (
            f"- 权利金按 Black–Scholes 估算。逐日 IV 为当时可得的 {config['backtest']['study']['volatility_window']} 日"
            f"年化实际波动率 × {config['path_study']['primary_iv']:g}。次日开盘估值只用前一收盘已知的波动率。"
            f"无股息，年利率 {config['backtest']['study']['annual_rate']:.1%}。期权到期前按欧式模型估值，不模拟美式提前行权。"
        ),
        (
            f"- 开仓和退出各扣 max(每股理论权利金 × {config['path_study']['slip_fraction']:.0%}, "
            f"${config['path_study']['slip_min']:.2f}/股)。退出净回收最低为零，虚值到期损失全部含成本权利金。未另计券商佣金。"
        ),
        (
            f"- 相邻 L2 间隔不超过 {config['backtest']['study']['cluster_gap']} 个交易日按链式规则归为一簇。所有信号的统计可能包含重叠市场路径。"
            "簇首结果用于检查这一影响。主统计使用已满到期观察窗的配对样本，逐笔表保留全部交易的已知状态。"
        ),
        (
            "- 正股日线支持信号回放，历史期权逐日买卖报价未接入。财报前后真实 IV 和波动率偏斜可能与模型不同。"
            "2026 年 12 月前的行情已用于此前研究，本次属于历史检验。"
        ),
        "",
        (
            "参考资料：[Yahoo Finance 日线](https://finance.yahoo.com/quote/MRNA/history/) · "
            "[Cboe 周期权](https://www.cboe.com/available_weeklys/) · "
            "[Cboe 历史期权收盘报价字段](https://datashop.cboe.com/option-eod-summary)。"
        ),
        "",
    ]
    report = output_dir / "l2_two_week_puts.md"
    report.write_text("\n".join(lines), encoding="utf8")
    return report
