"""Shared close-to-close Black–Scholes ledger. All cash amounts are per share."""
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from scipy.special import ndtri

from .study import option_mark


@dataclass(frozen=True)
class Rule:
    kind: str
    dte: int
    delta: float
    tp: str
    sl: str
    hold: int


class UnavailableContract(ValueError):
    """The specified leg geometry is not a debit spread on this date."""


def rules(level, grid):
    if level == 3:
        instruments = [(kind, d, k) for d in grid["call_days"] for kind in ("call", "bull")
                       for k in (grid["call_delta"] if kind == "call" else [0.50])]
    else:
        instruments = list(product(("put", "bear"), grid["put_days"], grid["put_delta"]))
    for instrument in instruments:
        for exits in product(grid["take_profit"], grid["stop_loss"], grid["hold_sessions"]):
            yield Rule(*instrument, *exits)


@lru_cache(maxsize=2)
def sessions(year):
    return mcal.get_calendar("NYSE").valid_days(f"{year}-01-01", f"{year}-12-31").tz_localize(None)


@lru_cache(maxsize=4096)
def expiry_session(day, dte, *, nearest_friday=False):
    target = pd.Timestamp(day) + pd.Timedelta(days=dte)
    if nearest_friday:
        target += pd.Timedelta(days=(4 - target.weekday() + 3) % 7 - 3)
    dates = sessions(target.year)
    pos = dates.searchsorted(target, side="right")
    return (dates[pos - 1] if pos else sessions(target.year - 1)[-1]).date().isoformat()


def trend_ok(row, slope):
    return bool(row.get("Close", np.nan) > row.get("sma200", np.nan)
                and (not slope or row.get("sma200_slope20", np.nan) > 0))


def add_path_features(frame, config):
    result = frame.copy()
    study = config["backtest"]["study"]
    result["rv20"] = np.log(frame.Close).diff().rolling(study["volatility_window"]).std() * np.sqrt(study["annual_sessions"])
    if "sma200" not in result:
        result["sma200"] = frame.Close.rolling(200).mean()
    result["sma200_slope20"] = (result.sma200 - result.sma200.shift(20)) / 20
    return result


def open_contract(day, spot, low, rv, rule, factor, cfg, rate):
    expiry = expiry_session(day, rule.dte)
    days = (pd.Timestamp(expiry) - pd.Timestamp(day)).days
    t = days / 365
    iv = rv * factor
    if not math.isfinite(iv) or iv <= 0 or spot <= 0:
        raise ValueError(f"Missing positive entry volatility/spot on {day}")
    sign = 1 if rule.kind in ("call", "bull") else -1
    def strike(delta):
        return spot * math.exp((rate + iv ** 2 / 2) * t - sign * ndtri(delta) * iv * math.sqrt(t))
    strikes = [strike(rule.delta)]
    if rule.kind == "bull":
        strikes.append(spot * (1 + cfg["grid"]["bull_short_otm"]))
        if strikes[1] <= strikes[0]:
            raise UnavailableContract("0.50 delta 买腿行权价不低于 130% 卖腿")
    if rule.kind == "bear":
        strikes.append(strike(cfg["grid"]["bear_short_delta"]))
    book = {"date": day, "expiry": expiry, "low": float(low), "rule": asdict(rule), "strikes": strikes,
                "factor": factor, "rate": rate, "sign": sign, "slip_fraction": cfg["slip_fraction"],
                "slip_min": cfg["slip_min"], "remaining": 1., "proceeds": 0., "peak": 0., "fills": [],
                "age": 0, "status": "open", "last_date": day, "spot": float(spot), "entry_iv": iv}
    mid, cost = quote(book, spot, rv, days)
    book.update(premium=mid, debit=mid + cost, entry_cost=cost, mark=mid,
                pnl=-2 * cost, roi=-2 * cost / (mid + cost))
    return book


def quote(book, spot, rv, days):
    if not math.isfinite(spot) or spot <= 0 or (days > 0 and (not math.isfinite(rv) or rv < 0)):
        raise ValueError("Cannot value option: missing daily close or trailing volatility")
    iv = max(rv * book["factor"], 1e-8)
    legs = [option_mark(spot, k, iv, book["rate"], days, book["sign"]) for k in book["strikes"]]
    mid = legs[0] - sum(legs[1:])
    costs = sum(max(p * book["slip_fraction"], book["slip_min"]) for p in legs)
    return float(mid), float(costs)


def advance(book, day, close, mid, cost, *, record=True):
    """Apply exactly one subsequent trading close. Repeated calls on a date are idempotent."""
    if book["status"] != "open" or day <= book["last_date"]:
        return
    if day > book["expiry"]:
        raise ValueError("Missing settlement close for " + book["expiry"])
    rule = book["rule"]
    book["age"] += 1
    book["last_date"] = day
    book["mark"] = mid
    net = mid - cost
    ret = net / book["debit"] - 1
    book["peak"] = max(book["peak"], ret)
    fraction = book["remaining"]
    reason = None
    if rule["sl"] == "signal_low" and close < book["low"]:
        reason = "信号低点止损"
    elif rule["sl"] == "loss50" and ret <= -0.50:
        reason = "权利金止损"
    elif rule["tp"] != "half_trail" and ret >= (0.5 if rule["tp"] == "tp50" else 1):
        reason = "止盈"
    elif rule["tp"] == "half_trail" and fraction == 0.5 and ret <= max(0.5, book["peak"] - 0.5):
        reason = "跟踪止盈"
    elif day == book["expiry"]:
        reason = "实际持有到到期"
    elif book["age"] >= rule["hold"]:
        reason = "时间止损"
    elif rule["tp"] == "half_trail" and fraction == 1 and ret >= 1:
        reason, fraction = "止盈一半", 0.5
    if reason:
        book["remaining"] -= fraction
        book["proceeds"] += fraction * net
        if record:
            book["fills"].append({"date": day, "fraction": fraction, "mid": mid, "cost": cost, "reason": reason})
        if book["remaining"] == 0:
            book.update(status="closed", exit_date=day, reason=reason)
    book["pnl"] = book["proceeds"] + book["remaining"] * net - book["debit"]
    book["roi"] = book["pnl"] / book["debit"]


def can_enter(last_exit, signal_day):
    """A fresh signal can enter at the close at which its cluster became flat."""
    return last_exit is not None and last_exit <= signal_day
