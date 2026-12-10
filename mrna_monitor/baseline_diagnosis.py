"""Frozen Baseline return diagnostics. Run from the repository root with python -m."""

from functools import lru_cache
from itertools import pairwise, permutations
from math import erf, expm1, fsum, isclose, log, log1p, sqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .a_robustness import END, EXCLUDE, OOS, START, check_fills
from .baseline_timing import analyze_timing, midrank
from .config import load_config
from .open_calls import high_quote
from .study import option_mark
from .variant_calls import Market, Variant
from .variant_study import check_baseline, read_inputs, write_csv

GREEKS = ("delta", "gamma", "theta", "vega")
COMPONENTS = tuple(k + "_usd" for k in (*GREEKS, "slippage", "spread_cost"))
INSTRUMENTS = ("option", "stock", "zero_cost")
CLASSES = ("方向对且赚钱", "方向对但亏钱", "方向错")


class QuoteState(NamedTuple):
    spot: float
    iv: float
    days: float  # Exact calendar days to the expiry session's close.


def call_delta(state, strike, rate):
    spot, iv, days = state
    if days <= 0:
        return float(spot > strike) + 0.5 * (spot == strike)
    t = days / 365
    d1 = (log(spot / strike) + (rate + iv**2 / 2) * t) / (iv * sqrt(t))
    return (1.0 + erf(d1 / sqrt(2))) / 2


def delta_stock_position(delta, contracts, multiplier, spot):
    shares = delta * contracts * multiplier
    return shares, shares * spot


def repricing_step(before, after, strike, rate):
    """Symmetric finite BS revaluation, separating tangent delta and integrated gamma."""

    @lru_cache(maxsize=8)
    def price(q):
        return option_mark(q.spot, strike, q.iv, rate, q.days, 1)

    result = dict.fromkeys(GREEKS, 0.0)
    for order in permutations(QuoteState._fields):
        current = before
        for field in order:
            nxt = current._replace(**{field: getattr(after, field)})
            change = price(nxt) - price(current)
            if field == "spot":
                linear = call_delta(current, strike, rate) * (nxt.spot - current.spot)
                result["delta"] += linear / 6
                result["gamma"] += (change - linear) / 6
            elif field == "iv":
                result["vega"] += change / 6
            else:
                result["theta"] += change / 6
            current = nxt
    return result


def break_even(entry_debit, initial_spot, strike, at_exit, rate, fraction, minimum):
    # At break-even the Baseline's sale proceeds (mid less effective slip) are positive.
    required_mid = max(entry_debit / (1 - fraction), entry_debit + minimum)

    def residual(s):
        return option_mark(s, strike, at_exit.iv, rate, at_exit.days, 1) - required_mid

    upper = max(initial_spot, strike) + required_mid
    while residual(upper) < 0:
        upper *= 2
    exit_spot = brentq(residual, initial_spot * 1e-9, upper)
    return {
        "expiry_exercise_breakeven_return": (strike + entry_debit) / initial_spot - 1,
        "expiry_net_breakeven_return": (strike + required_mid) / initial_spot - 1,
        "actual_exit_breakeven_spot": exit_spot,
        "actual_exit_breakeven_return": exit_spot / initial_spot - 1,
    }


def trade_marks(m, fill):
    frame = m.frame
    strike, expiry = fill["strike"], fill["expiry"]
    end = m.schedule.at[expiry, "market_close"]
    first = frame.index.get_loc(fill["entry"])
    last = frame.index.get_loc(fill["exit"])
    book = {**m.book_terms, "strikes": [strike]}
    for i in range(first, last + 1):
        day = frame.index[i]
        for opening in (True,) if i == last else (True, False):
            instant = m.schedule.at[day, "market_open" if opening else "market_close"]
            spot, mid, fee = m.mark(book, i, expiry, opening=opening)
            rv = frame.rv20.iat[i - int(opening)]
            remaining = (end - instant) / pd.Timedelta(days=1)
            state = QuoteState(spot, max(rv * book["factor"], 1e-8), remaining)
            yield day, opening, state, mid, max(0.0, mid - fee)


def diagnostic_leg(m, fill, multiplier, year_sessions):
    path = list(trade_marks(m, fill))
    entry, _, initial, entry_mid, _ = path[0]
    exit_day, _, final, exit_mid, exit_cash = path[-1]
    frame, terms = m.frame, m.book_terms
    strike, debit, rate = fill["strike"], fill["debit"], terms["rate"]
    np.testing.assert_allclose(
        [entry_mid, exit_mid, exit_cash],
        [fill["entry_mid"], fill["exit_mid"], fill["proceeds"]],
        rtol=1e-10,
        atol=1e-9,
    )
    entry_i = frame.index.get_loc(entry)
    prior_iv = (
        frame.rv20.shift(1).iloc[max(0, entry_i - year_sessions) : entry_i]
        * terms["factor"]
    ).dropna()
    delta = call_delta(initial, strike, rate)
    stock_shares, stock_cost = delta_stock_position(delta, 1, multiplier, initial.spot)
    stock_return = final.spot / initial.spot - 1
    realized = fill["pnl_usd"]
    stock_path = list(
        frame.High.loc[(frame.index >= entry) & (frame.index < exit_day)].items()
    )
    high_day, high_spot = max(
        [(entry, initial.spot), *stock_path, (exit_day, final.spot)], key=lambda x: x[1]
    )
    components = dict.fromkeys(GREEKS, 0.0)
    for left, right in pairwise(path):
        move = repricing_step(left[2], right[2], strike, rate)
        for greek in GREEKS:
            components[greek] += multiplier * move[greek]
    costs = -(fill["entry_slip"] + fill["exit_slip"]) * multiplier
    explained = fsum([*components.values(), costs])
    if not isclose(realized, explained, abs_tol=1e-6, rel_tol=1e-10):
        raise ValueError(f"BS bridge disagrees with the frozen fill on {entry.date()}")

    snapshots = []
    for day, opening, q, mid, proceeds in path:
        snapshots.append(
            {
                "day": day,
                "opening": opening,
                "option": multiplier * (proceeds - debit),
                "stock": stock_shares * (q.spot - initial.spot),
                "zero_cost": multiplier * (mid - entry_mid),
            }
        )
    curve = pd.DataFrame(snapshots)
    best = curve.loc[curve.option.idxmax()]
    mfe = max(0.0, best.option)
    intraday_mfe = mfe
    intraday_day = best.day if best.option > 0 else entry
    for day, bar in frame.loc[entry:exit_day].iloc[:-1].iterrows():
        high_return = high_quote(m, fill, day, bar)["peak_net_roi"]
        high_pnl = high_return * debit * multiplier
        if high_pnl > intraday_mfe:
            intraday_mfe, intraday_day = high_pnl, day
    capital = multiplier * debit
    option_roi = realized / capital
    leverage = delta * initial.spot / entry_mid
    daily = curve.groupby("day", sort=True)[list(INSTRUMENTS)].last()
    changes = daily.diff()
    changes.iloc[0] = daily.iloc[0]
    trade_class = (
        (CLASSES[0] if realized > 0 else CLASSES[1]) if stock_return > 0 else CLASSES[2]
    )
    row = {
        "signal_date": fill["signal"],
        "split": "train" if fill["signal"] < OOS else "oos",
        "leg": fill["leg"],
        "entry": entry,
        "exit": exit_day,
        "expiry": fill["expiry"],
        "exit_reason": fill["reason"],
        "contracts": 1,
        "multiplier": multiplier,
        "strike": strike,
        "entry_spot": initial.spot,
        "exit_spot": final.spot,
        "entry_iv": initial.iv,
        "exit_iv": final.iv,
        "prior_year_iv_percentile": midrank(prior_iv, initial.iv),
        "prior_iv_sessions": len(prior_iv),
        "entry_delta": delta,
        "entry_remaining_days": initial.days,
        "exit_remaining_days": final.days,
        "entry_premium_per_share": entry_mid,
        "entry_debit_per_share": debit,
        "exit_mid_per_share": exit_mid,
        "exit_net_per_share": exit_cash,
        "premium_to_spot": entry_mid / initial.spot,
        "debit_to_spot": debit / initial.spot,
        "entry_slip_usd": multiplier * fill["entry_slip"],
        "exit_slip_usd": multiplier * fill["exit_slip"],
        **break_even(
            debit,
            initial.spot,
            strike,
            final,
            rate,
            terms["slip_fraction"],
            terms["slip_min"],
        ),
        "holding_calendar_days": (exit_day - entry).days,
        "holding_sessions": frame.index.get_loc(exit_day) - entry_i,
        "stock_return": stock_return,
        "stock_mfe": high_spot / initial.spot - 1,
        "stock_mfe_date": high_day,
        "stock_mfe_calendar_days": (high_day - entry).days,
        "stock_mfe_sessions": frame.index.get_loc(high_day) - entry_i,
        "entry_leverage": leverage,
        "option_return": option_roi,
        "capture_rate": option_roi / (stock_return * leverage)
        if stock_return * leverage
        else np.nan,
        "option_cost_usd": capital,
        "realized_pnl_usd": realized,
        "option_mfe_usd": mfe,
        "option_mfe_return": mfe / capital,
        "option_mfe_date": best.day if best.option > 0 else entry,
        "option_mfe_mark": ("开盘" if best.opening else "收盘")
        if best.option > 0
        else "零起点",
        "option_best_open_pnl_usd": max(0.0, curve.loc[curve.opening, "option"].max()),
        "giveback_usd": mfe - realized,
        "option_intraday_proxy_mfe_usd": intraday_mfe,
        "option_intraday_proxy_mfe_date": intraday_day,
        "option_intraday_proxy_giveback_usd": intraday_mfe - realized,
        "trade_class": trade_class,
        **{k + "_usd": v for k, v in components.items()},
        "slippage_usd": costs,
        "spread_cost_usd": 0.0,
        "attributed_pnl_usd": explained,
        "reconciliation_error_usd": explained - realized,
        "stock_shares": stock_shares,
        "stock_cost_usd": stock_cost,
        "stock_pnl_usd": daily.stock.iloc[-1],
        "zero_cost_debit_usd": multiplier * entry_mid,
        "zero_cost_pnl_usd": daily.zero_cost.iloc[-1],
    }
    return row, changes


def drawdowns(trades, changes):
    chosen = [changes[(r.signal_date, r.leg)] for r in trades.itertuples()]
    increments = pd.concat(chosen).groupby(level=0).sum().sort_index()
    equity = increments.cumsum()
    return (equity.cummax().clip(lower=0) - equity).max()


def capital_profile(trades, calendar, start, end):
    dates = pd.DatetimeIndex(calendar)
    active = np.zeros(len(dates) + 1)
    for r in trades.itertuples():
        enter, exit_i = dates.get_indexer([r.entry, r.exit])
        if min(enter, exit_i) < 0:
            raise ValueError("Fill outside trading calendar")
        active[enter] += r.option_cost_usd
        active[exit_i] -= r.option_cost_usd
    occupied = np.cumsum(active[:-1])
    period = (dates >= start) & (dates <= end)
    net, cost, peak = (
        trades.realized_pnl_usd.sum(),
        trades.option_cost_usd.sum(),
        occupied.max(),
    )
    held = int((occupied[period] > 1e-7).sum())
    calendar_days = pd.date_range(start, end)
    daily_occupied = (
        pd.Series(occupied, index=dates)
        .reindex(calendar_days, method="ffill")
        .fillna(0)
    )
    held_days = int((daily_occupied > 1e-7).sum())
    years = len(calendar_days) / 365.2425
    roe = net / peak
    return {
        "net": net,
        "cost": cost,
        "roi": net / cost,
        "peak": peak,
        "peak_day": dates[occupied.argmax()],
        "on_peak": roe,
        "annualized": expm1(log1p(roe) / years)
        if roe > -1
        else (-1 if roe == -1 else np.nan),
        "invested_calendar_days": held_days,
        "calendar_days": len(calendar_days),
        "invested_calendar_fraction": held_days / len(calendar_days),
        "invested_sessions": held,
        "sessions": int(period.sum()),
        "invested_fraction": held / int(period.sum()),
    }


def comparison(trades, changes):
    results = []
    for name, part in [
        ("全期", trades),
        ("剔除 2026-08-07", trades[trades.signal_date != EXCLUDE]),
    ]:
        dd = drawdowns(part, changes)
        for instr, cost, pnl in [
            ("option", "option_cost_usd", "realized_pnl_usd"),
            ("stock", "stock_cost_usd", "stock_pnl_usd"),
            ("zero_cost", "zero_cost_debit_usd", "zero_cost_pnl_usd"),
        ]:
            net, capital = part[pnl].sum(), part[cost].sum()
            results.append(
                {
                    "sample": name,
                    "instrument": instr,
                    "net": net,
                    "cost": capital,
                    "roi": net / capital,
                    "drawdown": dd[instr],
                }
            )
    return pd.DataFrame(results)


def attribution_table(trades):
    cols = [
        "signal_date",
        "split",
        "leg",
        "entry",
        "exit",
        "trade_class",
        *COMPONENTS,
        "realized_pnl_usd",
        "attributed_pnl_usd",
        "reconciliation_error_usd",
    ]
    details = trades[cols].copy()
    details.insert(0, "row_type", "trade")
    details["contracts"] = trades.contracts
    groups = {
        "all": trades,
        "losses": trades[trades.realized_pnl_usd < 0],
        "train": trades[trades.split == "train"],
        "oos": trades[trades.split == "oos"],
        "ex_aug07": trades[trades.signal_date != EXCLUDE],
    }
    groups.update({c: trades[trades.trade_class == c] for c in CLASSES})
    records = []
    for name, group in groups.items():
        loss = -group.realized_pnl_usd.clip(upper=0).sum()
        record = (
            group[
                [
                    *COMPONENTS,
                    "realized_pnl_usd",
                    "attributed_pnl_usd",
                    "reconciliation_error_usd",
                ]
            ]
            .sum()
            .to_dict()
        )
        if name == "all":
            negative = -group[list(COMPONENTS)].clip(upper=0).sum()
            record["gross_component_losses_usd"] = negative.sum()
            record.update(
                {
                    k + "_gross_component_share": max(0, negative[k]) / negative.sum()
                    for k in COMPONENTS
                }
            )
        records.append(
            {
                "row_type": "summary",
                "group": name,
                "contracts": len(group),
                **record,
                "gross_losing_pnl_usd": loss,
                **(
                    {
                        k + "_loss_share": -record[k] / loss if loss else np.nan
                        for k in COMPONENTS
                    }
                    if name == "losses"
                    else {}
                ),
            }
        )
    return pd.concat([details, pd.DataFrame(records)], ignore_index=True)


def analyze():
    cfg = load_config()
    v = cfg["backtest"]["variants"]
    frame, candidates, _ = read_inputs(cfg)
    if (
        cfg["symbol"] != "MRNA"
        or frame.index[-1] != END
        or len(candidates) != 20
        or cfg["path_study"]["primary_iv"] != 1.2
    ):
        raise ValueError(
            "Expected the frozen MRNA 20-candidate study through 2026-12-09"
        )
    engine = Market(frame, cfg, cfg["path_study"]["primary_iv"])
    fills, _ = check_baseline(
        engine, Variant("Baseline"), candidates, v["reference_legs"], primary=True
    )
    check_fills(fills, Path(v["output"]) / "Baseline_timed.csv")
    if len(fills) != 26 or any(f["exit"] is None for f in fills):
        raise ValueError("Expected the 26 settled Baseline contracts")
    rows, changes = [], {}
    for fill in fills:
        row, move = diagnostic_leg(
            engine,
            fill,
            v["contract_shares"],
            cfg["backtest"]["study"]["annual_sessions"],
        )
        changes[(fill["signal"], fill["leg"])] = move
        rows.append(row)
    trades = pd.DataFrame(rows)
    scopes = [
        ("全期", START, END),
        ("训练期", START, OOS - pd.Timedelta(days=1)),
        ("样本外", OOS, END),
    ]
    profiles = pd.DataFrame(
        [
            {
                "sample": name,
                **capital_profile(
                    trades[trades.signal_date.between(start, end)],
                    frame.index,
                    start,
                    end,
                ),
            }
            for name, start, end in scopes
        ]
    )
    timing, raw = analyze_timing(frame, [c["signal"] for c in candidates])
    return (
        trades,
        attribution_table(trades),
        profiles,
        timing,
        raw,
        comparison(trades, changes),
    )


def main():
    from .baseline_diagnosis_report import render_report

    trades, attribution, profiles, timing, raw, controls = analyze()
    out = Path("reports")
    write_csv(out / "baseline_trade_diagnostics.csv", trades)
    write_csv(out / "timing_vs_random.csv", pd.concat([timing, raw], ignore_index=True))
    write_csv(out / "pnl_attribution.csv", attribution)
    (out / "baseline_return_diagnosis.md").write_text(
        render_report(trades, attribution, profiles, timing, raw, controls),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
