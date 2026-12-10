"""Per-signal, realized and marked equity accounting for the L3 comparison."""

import math
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import pandas as pd


def drawdown(changes):
    equity = high = worst = 0.0
    for day in sorted(changes):
        equity += changes[day]
        high = max(high, equity)
        worst = max(worst, high - equity)
    return worst


def signal_totals(rows, shares):
    groups = defaultdict(list)
    for p in rows:
        groups[p["signal"]].append(p)
    results = []
    for signal, positions in sorted(groups.items()):
        paid = sum(p["debit"] * shares for p in positions)
        pnl = sum(p["asof_pnl"] for p in positions)
        realized = sum(p["pnl_usd"] for p in positions if p["exit"] is not None)
        open_count = sum(p["exit"] is None for p in positions)
        events = sorted({day for p in positions for day in p["earnings_dates"]})
        results.append(
            {
                "signal": signal,
                "entries": len(positions),
                "capital": paid,
                "net": pnl,
                "roi": pnl / paid,
                "realized": realized,
                "unrealized": pnl - realized,
                "open_units": open_count,
                "earnings": bool(events),
                "dates": ",".join(events),
            }
        )
    return results


def score(rows, settings):
    groups = signal_totals(rows, settings["contract_shares"])
    settled = [g for g in groups if not g["open_units"]]
    paid = sum(g["capital"] for g in groups)
    net = sum(g["net"] for g in groups)

    def excluded(drop):
        kept = [g for g in groups if g["signal"] not in drop]
        pnl = sum(g["net"] for g in kept)
        cost = sum(g["capital"] for g in kept)
        return pnl, pnl / cost if cost else np.nan

    trim = sorted(
        (g for g in groups if g["net"] > 0), key=lambda g: (-g["net"], g["signal"])
    )[: settings["trim_winners"]]
    ex_day = excluded({pd.Timestamp(settings["excluded_signal"])})
    ex_top = excluded({g["signal"] for g in trim})
    positive = sum(g["net"] for g in settled if g["net"] > 0)
    negative = -sum(g["net"] for g in settled if g["net"] < 0)
    realized = defaultdict(float)
    marked = defaultdict(float)
    for pos in rows:
        if pos["exit"] is not None:
            realized[pos["exit"]] += pos["pnl_usd"]
        for day, delta in pos["equity_changes"].items():
            marked[day] += delta
    return {
        "entries": len(groups),
        "units": len(rows),
        "open_units": sum(g["open_units"] for g in groups),
        "settled": len(settled),
        "capital": paid,
        "net": net,
        "roi": net / paid if paid else np.nan,
        "realized": sum(realized.values()),
        "unrealized": net - sum(realized.values()),
        "win": sum(g["net"] > 0 for g in settled) / len(settled) if settled else np.nan,
        "pf": positive / negative if negative else (math.inf if positive else np.nan),
        "max_loss": max([0.0, *[-g["net"] for g in settled]]),
        "median_roi": float(np.median([g["roi"] for g in settled]))
        if settled
        else np.nan,
        "realized_dd": drawdown(realized),
        "marked_dd": drawdown(marked),
        "ex_date_net": ex_day[0],
        "ex_date_roi": ex_day[1],
        "ex_top_net": ex_top[0],
        "ex_top_roi": ex_top[1],
        "dropped": ",".join(str(g["signal"].date()) for g in trim),
    }


def neighbor_map(cases):
    """A neighbor differs by a single adjacent numerical axis or categorical switch."""
    groups = defaultdict(list)
    for c in cases:
        groups[(c.family, c.add if c.family == "C" else "")].append(c)
    result = {}
    for items in groups.values():
        dims = {k: sorted({getattr(c, k) for c in items}) for k in asdict(items[0])}
        lookup = {tuple(asdict(c).values()): c.key for c in items}
        for c in items:
            neighbors = []
            values = asdict(c)
            for k, domain in dims.items():
                if len(domain) < 2:
                    continue
                actual = values[k]
                j = domain.index(actual)
                alt = (
                    [v for v in domain if v != actual]
                    if isinstance(actual, str)
                    else domain[max(0, j - 1) : j] + domain[j + 1 : j + 2]
                )
                for v in alt:
                    match = lookup.get(tuple({**values, k: v}.values()))
                    if match:
                        neighbors.append(match)
            result[c.key] = sorted(set(neighbors))
    return result


def after_sale(
    m, entry, exit_day, expiry, strike, short_strike, debit, entry_mid, floor_cash
):
    """Ex-post stock high and same-contract valuation, never called by execution."""
    if m.frame.index[-1] < expiry:
        return {"observation": "数据尚未覆盖到期日"}
    window = m.frame.loc[exit_day:expiry]
    high_day = window.High.idxmax()
    bar = window.loc[high_day]
    spot = float(bar.High)
    i = m.days.get_loc(high_day)
    op, cl = m.schedule.loc[high_day, ["market_open", "market_close"]]
    if spot == bar.Open:
        first = middle = last = op
        timing = "开盘已有同价"
    elif spot == bar.Close:
        first = middle = last = cl
        timing = "收盘已有同价"
    else:
        first, middle, last = op, op + (cl - op) / 2, cl
        timing = "时刻未知，取交易时段中点"
    strikes = [strike, short_strike] if short_strike else [strike]
    book = {**m.book_terms, "strikes": strikes}
    rv = m.frame.rv20.iat[i - 1]

    def cash(mid, fee):
        return max(0.0, mid - fee) if floor_cash else mid - fee

    def val(instant):
        mid, fee = m.quote_at(book, spot, rv, expiry, instant)
        return mid, cash(mid, fee) / debit - 1

    mid, roi = val(middle)
    bounds = [val(first)[1], val(last)[1]]
    entry_spot = m.frame.at[entry, "Open"]
    exit_spot = m.frame.at[exit_day, "Open"]
    prev = m.frame.High.iloc[m.days.get_loc(entry) : m.days.get_loc(exit_day)]
    out = {
        "observation": "已覆盖到期日",
        "peak_date": high_day,
        "peak_day": (high_day - entry).days,
        "peak_spot": spot,
        "peak_stock_from_exit": spot / exit_spot - 1,
        "peak_stock_from_entry": spot / entry_spot - 1,
        "new_high_since_entry": spot
        > max(exit_spot, prev.max() if len(prev) else exit_spot),
        "peak_time_basis": timing,
        "peak_iv": rv * book["factor"],
        "peak_mid": mid,
        "peak_premium_gain": mid / entry_mid - 1 if entry_mid > 0 else np.nan,
        "peak_net_roi": roi,
        "peak_net_time_low": min(bounds),
        "peak_net_time_high": max(bounds),
    }
    later = window.Open.iloc[1:]
    if len(later):
        best = later.idxmax()
        spot, mid, fee = m.mark(book, m.days.get_loc(best), expiry, opening=True)
        out.update(
            later_open_date=best,
            later_open_day=(best - entry).days,
            later_open_spot=spot,
            later_open_stock_from_exit=spot / exit_spot - 1,
            later_open_net_roi=cash(mid, fee) / debit - 1,
        )
    return out
