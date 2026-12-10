"""Next-open event study for three-week calls on confirmed, publishable L3 signals."""

import math
from pathlib import Path

import pandas as pd

from .earnings import EventCalendar, verified_release_dates
from .path_options import expiry_session, quote
from .short_puts import EXACT, WEEKLY, chart_signals, statistics
from .study_report import fmt, table

CLOSE = "收盘检查"
LIMIT = "盘中限价估算"
COLUMNS = [
    "signal",
    "codes",
    "cluster",
    "signal_close",
    "otm",
    "early_target",
    "mode",
    "expiry_rule",
    "iv_factor",
    "entry",
    "spot",
    "strike",
    "entry_iv",
    "premium",
    "entry_cost",
    "debit",
    "regular_from",
    "expiry",
    "mature",
    "exit",
    "exit_method",
    "exit_spot",
    "exit_mid",
    "exit_cost",
    "net_proceeds",
    "roi",
    "pnl_usd",
    "reason",
    "event_group",
    "events",
]


def limit_fill(book, bar, prev_vol, remaining, limit):
    """Check the modeled opening bid and daily high against a resting net limit."""
    mid, cost = quote(book, bar.Open, prev_vol, remaining)
    if mid - cost >= limit:
        return "开盘", float(bar.Open), mid, mid - cost
    high_mid, high_cost = quote(book, bar.High, prev_vol, remaining)
    if high_mid - high_cost >= limit:
        # The underlying high establishes reachability, not the execution price.
        mid = max(limit + book["slip_min"], limit / (1 - book["slip_fraction"]))
        return "盘中限价", None, mid, limit
    return None


def simulate_call(
    frame, signal_i, otm, cfg, *, early_target, mode=CLOSE, weekly=False, iv_factor=None
):
    strategy, pricing = cfg["backtest"]["three_week_call"], cfg["path_study"]
    dte, hold = strategy["dte_days"], strategy["profit_check_days"]
    if not 0 < hold < dte or early_target <= 0 or otm < 0:
        raise ValueError(
            "Expected 0 < holding gate < expiry, a positive early target and nonnegative OTM fraction"
        )
    if mode not in (CLOSE, LIMIT):
        raise ValueError(f"Unsupported execution mode {mode}")
    tick = strategy["modeled_net_price_tick"]
    if tick <= 0:
        raise ValueError("Expected positive modeled net price increment")
    factor = pricing["primary_iv"] if iv_factor is None else iv_factor
    trade = {
        "otm": otm,
        "early_target": early_target,
        "mode": mode,
        "expiry_rule": WEEKLY if weekly else EXACT,
        "iv_factor": factor,
        "mature": False,
        "reason": "等待下一交易日开盘",
    }
    entry_i = signal_i + 1
    if entry_i == len(frame):
        return trade
    entry = frame.index[entry_i]
    spot = float(frame.Open.iat[entry_i])
    rv = frame.rv20.iat[signal_i]
    if not math.isfinite(rv) or rv <= 0:
        raise ValueError(f"Missing trailing entry volatility before {entry.date()}")
    strike = spot * (1 + otm)
    expiry = pd.Timestamp(
        expiry_session(entry.date().isoformat(), dte, nearest_friday=weekly)
    )
    regular = entry + pd.Timedelta(days=hold)
    if regular > expiry:
        raise ValueError("Minimum holding gate is after the adjusted expiry")
    book = {
        "strikes": [strike],
        "sign": 1,
        "factor": factor,
        "rate": cfg["backtest"]["study"]["annual_rate"],
        "slip_fraction": pricing["slip_fraction"],
        "slip_min": pricing["slip_min"],
    }
    premium, entry_cost = quote(book, spot, rv, (expiry - entry).days)
    debit = premium + entry_cost
    if debit <= 0:
        raise ValueError("Nonpositive modeled entry debit")
    regular_i = frame.index.searchsorted(regular)
    trade.update(
        entry=entry.date().isoformat(),
        spot=spot,
        strike=strike,
        entry_iv=rv * factor,
        premium=premium,
        entry_cost=entry_cost,
        debit=debit,
        regular_from=regular.date().isoformat(),
        expiry=expiry.date().isoformat(),
        mature=expiry <= frame.index[-1],
        reason="持仓中",
    )
    for i in range(entry_i, frame.index.searchsorted(expiry, side="right")):
        day, bar = frame.index[i], frame.iloc[i]
        early = day < regular
        target = debit * (1 + early_target) if early else debit
        remaining = (expiry - day).days
        fill = None
        if mode == LIMIT:
            limit = (math.floor(target / tick + 1e-11) + 1) * tick
            fill = limit_fill(book, bar, frame.rv20.iat[i - 1], remaining, limit)
        if fill is None:
            mid, cost = quote(book, bar.Close, bar.rv20, remaining)
            proceeds = max(0.0, mid - cost)
            hit = proceeds >= limit if mode == LIMIT else proceeds > target
            if not hit and day < expiry:
                continue
            method = "到期结算" if day == expiry else "收盘"
            fill = method, float(bar.Close), mid, proceeds
        method, exit_spot, mid, proceeds = fill
        if method == "到期结算":
            reason = method
        elif early:
            reason = "提前达标"
        elif i == regular_i:
            reason = "满两周首检盈利"
        else:
            reason = "随后转盈"
        trade.update(
            exit=day.date().isoformat(),
            exit_method=method,
            exit_spot=exit_spot,
            exit_mid=mid,
            exit_cost=mid - proceeds,
            net_proceeds=proceeds,
            roi=(proceeds - debit) / debit,
            pnl_usd=100 * (proceeds - debit),
            reason=reason,
        )
        break
    if trade["mature"] and not trade.get("exit"):
        raise ValueError(f"Missing settlement bar for {expiry.date()}")
    return trade


def cluster_conflicts(ledger):
    """Identify an earlier accepted order still open at the next signal's close."""
    blocked_by = pd.Series(index=ledger.index, dtype=object)
    keys = ["cluster", "otm", "early_target", "mode", "expiry_rule", "iv_factor"]
    for _, group in ledger.groupby(keys, sort=False):
        prior = None
        for trade in group.sort_values("signal").itertuples():
            if pd.isna(trade.entry):
                continue
            if prior is not None and (pd.isna(prior.exit) or prior.exit > trade.signal):
                blocked_by.at[trade.Index] = prior.signal
            else:
                prior = trade
    return blocked_by


def build_call_trades(frame, published, cfg):
    strategy, pricing = cfg["backtest"]["three_week_call"], cfg["path_study"]
    target, base_iv = strategy["early_net_return"], pricing["primary_iv"]
    cases = [
        (early, mode, False, base_iv)
        for early in dict.fromkeys([target, strategy["alternative_early_net_return"]])
        for mode in (CLOSE, LIMIT)
    ]
    cases += [(target, CLOSE, True, base_iv)]
    cases += [
        (target, CLOSE, False, v) for v in pricing["grid"]["iv_factors"] if v != base_iv
    ]
    calendar = EventCalendar(pricing, verified_release_dates(cfg))
    trades = []
    for event in published:
        day = event["date"]
        index = frame.index.get_loc(pd.Timestamp(day))
        for early, mode, weekly, iv in cases:
            for otm in strategy["otm_fractions"]:
                t = simulate_call(
                    frame,
                    index,
                    otm,
                    cfg,
                    early_target=early,
                    mode=mode,
                    weekly=weekly,
                    iv_factor=iv,
                )
                if t.get("exit"):
                    t["event_group"], t["events"] = calendar.classify(
                        t["entry"], t["exit"]
                    )
                trades.append(
                    dict(
                        signal=day,
                        codes=",".join(event["signals"]),
                        cluster=event["cluster"],
                        signal_close=event["price"],
                        **t,
                    )
                )
    ledger = pd.DataFrame.from_records(trades, columns=COLUMNS)
    ledger["blocked_by_signal_if_single"] = cluster_conflicts(ledger)
    return ledger


def strike_name(otm):
    return "平值" if otm == 0 else f"虚值 {otm:.0%}"


def summary(sample, strikes):
    result = []
    for otm in strikes:
        group = sample[sample.otm.eq(otm) & sample.mature.eq(True)]
        n, wins, rate, payoff, _, mean = statistics(group)
        result.append(
            [
                strike_name(otm),
                n,
                wins,
                rate,
                payoff,
                fmt(group.roi.median(), True),
                mean,
            ]
        )
    return result


HEADERS = [
    "行权价",
    "完整样本",
    "盈利笔数",
    "胜率",
    "盈亏比",
    "净收益率中位数",
    "平均净收益率",
]


def write_short_call_study(frame, events, cfg, output_dir, source):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = [e for e in events if e["level"] == 3]
    signals = chart_signals(frame, candidates, cfg)
    if len({e["date"] for e in signals}) != len(signals):
        raise ValueError("Expected one published L3 per signal day")
    trades = build_call_trades(frame, signals, cfg)
    trades.to_csv(
        output_dir / "l3_call_trades.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.10g",
    )
    s, p = cfg["backtest"]["three_week_call"], cfg["path_study"]
    dte, hold = s["dte_days"], s["profit_check_days"]
    main, alternate, strikes = (
        s["early_net_return"],
        s["alternative_early_net_return"],
        s["otm_fractions"],
    )
    exact = trades[trades.expiry_rule.eq(EXACT) & trades.iv_factor.eq(p["primary_iv"])]
    primary = exact[exact.early_target.eq(main) & exact["mode"].eq(CLOSE)]
    complete = primary[primary.mature.eq(True)]
    start = min(item["start"] for item in cfg["backtest"]["periods"])
    sessions = frame.loc[start:]
    if sessions.empty:
        raise ValueError("No trading sessions within configured study period")
    report = [
        f"# MRNA 收盘确认 L3 后的 {dte} 天看涨期权",
        "",
        (
            f"回放 {sessions.index[0].date()} 至 {sessions.index[-1].date()}，日线取自{source}。"
            f"按现行规则共 {len(candidates)} 个 L3 候选日，应用均线、簇内持仓及合约条件后有 {len(signals)} 个可推送信号。"
            f"其中 {complete.signal.nunique()} 个已走完到期观察期，来自 {complete.cluster.nunique()} 个信号簇。"
            "在每个信号上分别模拟各行权价，各笔收益按同额投入计。"
        ),
        "",
        "[逐笔交易明细](l3_call_trades.csv) · [查看图中 L3 的日期及 K 线](mrna_signals.html)",
        "",
        f"## 收盘判断，前 {hold} 天净收益严格超过 {main:.0%} 时提前卖出",
        "",
        *table(HEADERS, summary(complete, strikes)),
        (
            f"满 {hold} 个自然日起在首个扣成本后盈利的收盘卖出，直到到期。"
            "盈亏比为盈利交易的平均净收益率除以亏损交易平均净收益率的绝对值。每笔收益的分母是含开仓成本的投入。"
        ),
        "",
        "## 同簇持仓须先平仓的对照",
        "",
        (
            "次日开盘下单时要求同簇上一笔已经在本次信号日收盘或之前退出。"
            "每种行权价独立跟踪持仓。跳过的订单不占用资金，也不会推迟下次入场。"
        ),
        "",
        *table(
            HEADERS,
            summary(complete[complete.blocked_by_signal_if_single.isna()], strikes),
        ),
    ]
    conflicts = primary[primary.blocked_by_signal_if_single.notna()]
    if not conflicts.empty:
        exits = primary.set_index(["signal", "otm"])["exit"]
        report += table(
            ["跳过的 L3", "行权价", "拟买入日", "仍持有的信号", "前一笔平仓日"],
            [
                [
                    r.signal,
                    strike_name(r.otm),
                    r.entry,
                    r.blocked_by_signal_if_single,
                    exits.loc[(r.blocked_by_signal_if_single, r.otm)],
                ]
                for r in conflicts.itertuples()
            ],
        )
    report += [
        "## 信号逐笔对照",
        "",
    ]
    per_signal = []
    for day, group in primary.groupby("signal", sort=True):
        trade = group.iloc[0]
        outcomes = []
        for otm in strikes:
            g = group[group.otm.eq(otm)].iloc[0]
            outcomes.append(
                f"{g['exit']} / {g['reason']} / {g['roi']:+.1%}"
                if pd.notna(g["exit"])
                else g["reason"]
            )
        per_signal.append(
            [
                day,
                trade.codes,
                trade.entry if pd.notna(trade.entry) else "待开盘",
                trade.expiry if pd.notna(trade.expiry) else "—",
                *outcomes,
            ]
        )
    report += table(
        [
            "L3 信号日",
            "触发",
            "买入日",
            "到期日",
            *[strike_name(k) + " 平仓日 / 原因 / 净收益" for k in strikes],
        ],
        per_signal,
    )
    variants = [
        (
            f"提前净赚 >{alternate:.0%}（收盘）",
            exact[exact.early_target.eq(alternate) & exact["mode"].eq(CLOSE)],
        ),
        (
            f"提前净赚 >{main:.0%}（盘中）",
            exact[exact.early_target.eq(main) & exact["mode"].eq(LIMIT)],
        ),
        (
            f"提前净赚 >{alternate:.0%}（盘中）",
            exact[exact.early_target.eq(alternate) & exact["mode"].eq(LIMIT)],
        ),
        ("邻近周五到期（收盘）", trades[trades.expiry_rule.eq(WEEKLY)]),
    ]
    for iv in p["grid"]["iv_factors"]:
        if iv != p["primary_iv"]:
            variants.append((f"IV ×{iv:g}（收盘）", trades[trades.iv_factor.eq(iv)]))
    report += [
        "## 不同卖出时点、阈值与到期日",
        "",
        *table(
            ["对照", *HEADERS],
            [
                [label, *row]
                for label, group in variants
                for row in summary(group, strikes)
            ],
        ),
    ]
    subsets = []
    for period in cfg["backtest"]["periods"]:
        end = (
            str(frame.index[-1].date()) if period["end"] == "latest" else period["end"]
        )
        subsets.append(
            (period["name"], complete[complete.signal.between(period["start"], end)])
        )
    subsets.append(
        ("剔除财报及配置事件的持仓", complete[complete.event_group.eq("无事件")])
    )
    report += [
        "## 分段与事件敏感性",
        "",
        *table(
            ["样本", *HEADERS],
            [[label, *row] for label, g in subsets for row in summary(g, strikes)],
        ),
    ]
    tails = []
    for otm in strikes:
        g = complete[complete.otm.eq(otm)]
        if not g.empty:
            best = g.loc[g.roi.idxmax()]
            other = g.drop(best.name)
            tails.append(
                [
                    strike_name(otm),
                    best.signal,
                    best["exit"],
                    fmt(best.roi, True),
                    len(other),
                    fmt(other.roi.mean(), True),
                    statistics(other)[3],
                ]
            )
    report += table(
        [
            "行权价",
            "最大收益的信号日",
            "平仓日",
            "该笔净收益",
            "其余样本数",
            "其余平均净收益",
            "其余盈亏比",
        ],
        tails,
    )
    if not complete.empty:
        best = complete.loc[complete.roi.idxmax()]
        j = frame.index.get_loc(pd.Timestamp(best["exit"]))
        prev, close = frame.Close.iloc[j - 1 : j + 1]
        report += [
            (
                f"全表最高收益出自 {best.signal} 的 L3。该合约在 {best['exit']} 收盘估值平仓，"
                f"当天正股由前收 {prev:.2f} 美元变至 {close:.2f} 美元（{close / prev - 1:+.2%}）。"
                "表中的剔除单笔结果用于衡量这一次交易对均值的影响。[正股日行情](https://finance.yahoo.com/quote/MRNA/history/)"
            ),
            "",
        ]
    report += [
        "## 成交与数据口径",
        "",
        f"- 次一交易日开盘买入。行权价为开盘股价 ×（1 + 虚值比例）。目标到期日为开仓后第 {dte} 个自然日，遇休市提前到上一交易日。周五对照使用最接近该目标的名义周五，休市同样提前。",
        f"- 默认从入场当天收盘开始检查。满 {hold} 天前卖出要求净回收严格超过投入的 {1 + main:g} 倍。满 {hold} 天起严格大于投入即可卖出，若休市则在下一交易日检查。最后仍持有的合约按到期收盘内在价值结算。到期未完整可观察的信号保留在明细中。",
        f"- 使用 Black–Scholes 欧式看涨估值，零股息，年化无风险利率 {cfg['backtest']['study']['annual_rate']:.1%}。开盘使用上一收盘可得的 {cfg['backtest']['study']['volatility_window']} 日实际波动率，收盘使用当日更新的数值，主模型均乘 {p['primary_iv']:g}。开平各扣每股权利金的 {p['slip_fraction']:.0%} 与每股 {p['slip_min']:.2f} 美元中较大者，净回收最低为零。",
        f"- 盘中对照用前一收盘的波动率、当日正股开盘和最高价估计能否触及卖价。模拟卖出限价取严格超过当期收益门槛的下一档净回收额，每档 {s['modeled_net_price_tick']:.2f} 美元/股。开盘跳过限价时按估算开盘价卖出，盘内触及按限价卖出，其余在收盘用更新后的波动率检查。到期日的盘中估算按零剩余天数处理。",
        "- 模型使用连续行权价和理论到期日。核实真实可交易合约及盘中成交需要历史期权链和逐笔报价。尤其在重大事件前，真实隐含波动率可能高于历史波动率估计。[Cboe 历史期权价格与报价字段](https://datashop.cboe.com/option-eod-summary)",
        "- 事件按实际入场至平仓日（含首尾）标记，使用项目的已核对财报日期及配置事件。2026 年 12 月之前的数据已用于此前研究。",
        "",
    ]
    path = output_dir / "l3_three_week_calls.md"
    path.write_text("\n".join(report), encoding="utf8")
    return path
