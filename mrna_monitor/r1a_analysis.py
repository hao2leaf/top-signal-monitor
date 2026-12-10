"""R1a close signals, forward opportunity measurements and a next-open option ledger."""

import pandas as pd

from .call_addon import CallAddonReplay
from .round_calls import replay_rounds
from .signals import regime_filter_status
from .state import empty_state, process_close

WINDOWS = (5, 10, 15)


def iso(date):
    return (
        pd.Timestamp(date).date().isoformat()
        if date is not None and not pd.isna(date)
        else ""
    )


def median(series):
    v = pd.Series(series, dtype=float).dropna()
    return float(v.median()) if len(v) else None


def signals(frame, cfg):
    state, records, previous, head = empty_state(), [], {}, {}
    gap = cfg["backtest"]["study"]["cluster_gap"]
    for i in range(len(frame)):
        events = process_close(frame, i, state, cfg, filter_l2_for_backtest=False)
        for event in events:
            if event["type"] not in ("level2", "level3"):
                continue
            day, level, bar = event["date"], event["level"], frame.iloc[i]
            starts = level not in previous or i - previous[level] > gap
            if starts:
                head[level] = day
            previous[level] = i
            screened, _ = regime_filter_status(bar, cfg)
            records.append(
                {
                    "date": day,
                    "level": level,
                    "codes": "+".join(event["signals"]),
                    "pos": i,
                    "cluster": head[level],
                    "head": bool(starts),
                    "screen": bool(screened) if level == 2 else None,
                    "swing": event["swing_id"],
                    "close": float(bar.Close),
                    "high": float(bar.High),
                    "low": float(bar.Low),
                    "drawdown": 100 * float(bar.distance60),
                    "parent_l2": state["level2_events"][-1]["date"]
                    if level == 3
                    else "",
                    "invalid": "",
                    "cleared": "",
                    "follow5": None,
                    "follow10": None,
                    "follow15": None,
                }
            )
    invalid = {e["signal_date"]: e["date"] for e in state["invalidations"]}
    for s in records:
        i = s["pos"]
        if s["level"] == 2:
            s["invalid"] = invalid.get(s["date"], "")
        else:
            closes = frame.Close.iloc[i + 1 :]
            below = closes[closes < s["low"]]
            s["cleared"] = iso(below.index[0]) if not below.empty else ""
        for w in WINDOWS:
            if i + w < len(frame):
                s[f"follow{w}"] = 100 * (float(frame.Close.iat[i + w]) / s["close"] - 1)
    return records, state


def timing(frame, events, depth):
    l3 = [e for e in events if e["level"] == 3]
    dates = pd.DatetimeIndex([pd.Timestamp(e["date"]) for e in l3])
    heads = pd.DatetimeIndex([pd.Timestamp(e["date"]) for e in l3 if e["head"]])
    ordinary = ~frame.index.isin(dates) & frame.sma200.notna()
    comparable = ordinary & frame.Close.gt(frame.sma200) & frame.distance60.ge(depth)
    details = pd.DataFrame(index=dates)
    details.index.name = "L3信号日"
    details["代码"] = [e["codes"] for e in l3]
    details["簇首日"] = [e["cluster"] for e in l3]
    stats, trim = [], []
    for w in WINDOWS:
        # Rolling maximum ending at t+w is exactly High[t+1:t+w+1].
        forward = (
            frame.High.rolling(w, min_periods=w).max().shift(-w) / frame.Close - 1
        ) * 100
        peaks = forward.reindex(dates)
        ordinary_ret = forward[ordinary].dropna()
        controls = forward[comparable].dropna()
        yearly = controls.groupby(controls.index.year)
        matched = pd.Series(dates.year.map(yearly.median()), index=dates, dtype=float)
        count = (
            pd.Series(dates.year.map(yearly.size()), index=dates).fillna(0).astype(int)
        )
        excess = (peaks - matched).dropna()
        a, b = median(peaks), median(ordinary_ret)
        stats.append(
            {
                "交易日": w,
                "完整信号": int(peaks.count()),
                "信号中位(%)": a,
                "普通日数": int(ordinary_ret.count()),
                "普通日中位(%)": b,
                "相对普通日(pp)": a - b if a is not None and b is not None else None,
                "可匹配信号": len(excess),
                "匹配超额中位(pp)": median(excess),
                "完整簇首": int(forward.reindex(heads).count()),
                "簇首中位(%)": median(forward.reindex(heads)),
            }
        )
        details[f"{w}日最高涨幅(%)"] = peaks
        details[f"{w}日同年同条件对照日数"] = count
        details[f"{w}日同年同条件中位(%)"] = matched
        details[f"{w}日匹配超额(pp)"] = peaks - matched
        for k in (0, 1, 2):
            out = peaks[peaks > 0].sort_values(ascending=False, kind="stable").head(k)
            remaining = peaks.drop(index=out.index).dropna()
            trim.append(
                {
                    "口径": f"正股{w}日最高涨幅",
                    "剔除目标": k,
                    "实际剔除": len(out),
                    "剔除对象": "、".join(iso(d) for d in out.index),
                    "余下笔数": len(remaining),
                    "剩余收益率中位(%)": median(remaining),
                }
            )
    session_dates = frame.index.to_series()
    details["正股买入日"] = session_dates.shift(-1).reindex(dates).map(iso)
    details["正股买入开盘"] = frame.Open.shift(-1).reindex(dates)
    details["正股第15日卖出日"] = session_dates.shift(-15).reindex(dates).map(iso)
    details["正股第15日卖出收盘"] = frame.Close.shift(-15).reindex(dates)
    details["15日持有涨跌(%)"] = (
        frame.Close.shift(-15) / frame.Open.shift(-1) - 1
    ).reindex(dates) * 100
    holding = details["15日持有涨跌(%)"].dropna()
    for k in (0, 1, 2):
        out = holding[holding > 0].sort_values(ascending=False, kind="stable").head(k)
        remain = holding.drop(index=out.index)
        trim.append(
            {
                "口径": "正股次开买入持至第15日收盘",
                "剔除目标": k,
                "实际剔除": len(out),
                "剔除对象": "、".join(iso(d) for d in out.index),
                "余下笔数": len(remain),
                "剩余收益率中位(%)": median(remain),
            }
        )
    return stats, details.reset_index(), trim


GROUP_COLUMNS = [
    "L3信号日",
    "代码",
    "首仓买入日",
    "首仓平仓日",
    "首仓收益率(%)",
    "首仓净盈亏($)",
    "补仓买入日",
    "补仓平仓日",
    "补仓收益率(%)",
    "补仓净盈亏($)",
    "整组投入($)",
    "整组收益率(%)",
    "整组净盈亏($)",
    "状态",
    "轮次",
    "入场性质",
]
LEG_COLUMNS = [
    "L3信号日",
    "仓位",
    "代码",
    "计划买入日",
    "买入日",
    "平仓日",
    "止盈触发收盘日",
    "计划卖出日",
    "理论到期日",
    "行权价",
    "买入正股开盘",
    "卖出正股开盘",
    "买入模型价",
    "买入滑点",
    "每股买入成本",
    "卖出模型价",
    "卖出滑点",
    "每股卖出净回收",
    "投入($)",
    "净盈亏($)",
    "收益率(%)",
    "平仓原因",
    "状态",
    "轮次",
    "入场性质",
]
DECISION_COLUMNS = [
    "候选日",
    "代码",
    "簇首日",
    "决定",
    "原因",
    "关联信号",
    "上一笔补仓日",
    "上一笔冷却结束可接信号日",
    "轮次",
    "入场性质",
]


def options(frame, events, cfg):
    candidates = [
        {"date": e["date"], "signals": e["codes"].split("+"), "cluster": e["cluster"]}
        for e in events
        if e["level"] == 3
    ]
    market = CallAddonReplay(frame, cfg)
    orders, decisions = replay_rounds(market, candidates, cfg["backtest"]["timed_call"])
    pairs, legs = {}, []
    for p in orders:
        signal = iso(p["signal"])
        side = "首仓" if p["leg"] == "信号仓" else "补仓"
        entry, exit_day = iso(p["entry"]), iso(p["exit"])
        leg = dict(
            zip(
                LEG_COLUMNS,
                [
                    signal,
                    side,
                    p["codes"],
                    iso(p["scheduled_buy"]),
                    entry,
                    exit_day,
                    iso(p["sell_signal"]),
                    iso(p["scheduled_sell"]),
                    iso(p["expiry"]),
                    p.get("strike"),
                    p.get("entry_spot"),
                    p.get("exit_spot"),
                    p.get("entry_mid"),
                    p.get("entry_slip"),
                    p.get("debit"),
                    p.get("exit_mid"),
                    p.get("exit_slip"),
                    p.get("proceeds"),
                    100 * p["debit"] if entry else None,
                    p.get("pnl_usd"),
                    100 * p["roi"] if exit_day else None,
                    p["reason"] or "",
                    p["status"],
                    p["round"],
                    p["role"],
                ],
                strict=True,
            )
        )
        pairs.setdefault(signal, {})[side] = leg
        legs.append(leg)
    groups = []
    for signal, pair in pairs.items():
        base, add = pair["首仓"], pair.get("补仓", {})
        completed = (
            bool(base["买入日"])
            and len(pair) == 2
            and all(p["状态"] in ("已平仓", "未成交") for p in pair.values())
        )
        cost = sum(p["投入($)"] for p in pair.values() if p["买入日"])
        pnl = (
            sum(p["净盈亏($)"] for p in pair.values() if p["平仓日"])
            if completed
            else None
        )
        groups.append(
            dict(
                zip(
                    GROUP_COLUMNS,
                    [
                        signal,
                        base["代码"],
                        base["买入日"],
                        base["平仓日"],
                        base["收益率(%)"],
                        base["净盈亏($)"],
                        add.get("买入日", ""),
                        add.get("平仓日", ""),
                        add.get("收益率(%)"),
                        add.get("净盈亏($)"),
                        cost,
                        100 * pnl / cost if completed else None,
                        pnl,
                        "已平仓"
                        if completed
                        else (
                            "首仓未成交" if base["状态"] == "未成交" else "在途或持仓"
                        ),
                        base["轮次"],
                        base["入场性质"],
                    ],
                    strict=True,
                )
            )
        )
    audit = []
    for d in decisions:
        s = iso(d["signal"])
        base = pairs.get(s, {}).get("首仓")
        status = ("开仓" if base["买入日"] else base["状态"]) if base else "跳过"
        audit.append(
            dict(
                zip(
                    DECISION_COLUMNS,
                    [
                        s,
                        d["codes"],
                        d["cluster"],
                        status,
                        d["action"],
                        s if base else iso(d["prior_signal"]),
                        iso(d["prior_add"]),
                        iso(d["prior_first_eligible"]),
                        d["round"],
                        d["role"],
                    ],
                    strict=True,
                )
            )
        )
    return groups, legs, audit


def closed_rounds(groups):
    rounds = {}
    for g in groups:
        rounds.setdefault(g["轮次"], []).append(g)
    closed = []
    for run in rounds.values():
        actual = [g for g in run if g["状态"] != "首仓未成交"]
        if actual and all(g["状态"] == "已平仓" for g in actual):
            paid = sum(g["整组投入($)"] for g in actual)
            pnl = sum(g["整组净盈亏($)"] for g in actual)
            closed.append(
                {
                    "状态": "已平仓",
                    "L3信号日": actual[0]["L3信号日"],
                    "整组投入($)": paid,
                    "整组净盈亏($)": pnl,
                    "整组收益率(%)": 100 * pnl / paid,
                }
            )
    return closed


def option_sensitivity(groups, legs):
    result = []
    for title, records, pnlkey, paidkey, roikey in (
        ("期权交易组", groups, "整组净盈亏($)", "整组投入($)", "整组收益率(%)"),
        (
            "完整交易轮",
            closed_rounds(groups),
            "整组净盈亏($)",
            "整组投入($)",
            "整组收益率(%)",
        ),
        ("单张期权", legs, "净盈亏($)", "投入($)", "收益率(%)"),
    ):
        closed = [r for r in records if r["状态"] == "已平仓"]
        winners = sorted(
            [i for i, r in enumerate(closed) if r[pnlkey] > 0],
            key=lambda i: (-closed[i][pnlkey], closed[i]["L3信号日"], i),
        )
        for k in (0, 1, 2):
            excluded = winners[:k]
            keep = [r for i, r in enumerate(closed) if i not in excluded]
            net = sum(r[pnlkey] for r in keep)
            paid = sum(r[paidkey] for r in keep)
            result.append(
                {
                    "口径": title,
                    "剔除目标": k,
                    "实际剔除": len(excluded),
                    "剔除对象": "、".join(
                        closed[i]["L3信号日"] + closed[i].get("仓位", "")
                        for i in excluded
                    ),
                    "余下笔数": len(keep),
                    "盈利笔数": sum(r[pnlkey] > 0 for r in keep),
                    "剩余投入($)": paid,
                    "剩余净盈亏($)": net,
                    "剩余成本回报(%)": 100 * net / paid if paid else None,
                    "剩余收益率中位(%)": median([r[roikey] for r in keep]),
                }
            )
    return result
