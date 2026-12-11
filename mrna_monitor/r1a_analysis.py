"""R1a closing signals and forward equity returns."""

import pandas as pd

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
