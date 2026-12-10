"""Directional event study. All entry features are observable by the signal close."""
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri


def cluster_events(index, events, gap):
    """Single-link clusters per level. Only the first date is a trade."""
    clusters, last = [], {}
    for event in sorted(events, key=lambda e: e["date"]):
        level = event["level"]
        if level not in (2, 3):
            continue
        i = index.get_loc(pd.Timestamp(event["date"]))
        if level not in last or i - last[level]["last"] > gap:
            cluster = {"i": i, "last": i, "level": f"L{level}", "date": event["date"],
                           "codes": ",".join(event["signals"]), "hits": 0}
            clusters.append(cluster)
            last[level] = cluster
        last[level]["last"] = i
        last[level]["hits"] += 1
    return clusters


def option_mark(spot, strike, iv, rate, days, sign):
    if days <= 0:
        return max(0.0, sign * (spot - strike))
    t = days / 365
    width = iv * np.sqrt(t)
    d1 = (np.log(spot / strike) + (rate + iv ** 2 / 2) * t) / width
    return sign * (spot * ndtr(sign * d1) - strike * np.exp(-rate * t) * ndtr(sign * (d1 - width)))


def option_trade(frame, i, level, iv, cfg):
    settings = cfg["options"][level]
    sign = -1 if level == "L2" else 1
    days, rate = settings["days"], cfg["annual_rate"]
    spot = float(frame["Close"].iat[i])
    expiry = frame.index[i] + pd.Timedelta(days=days)
    result = {"strike": np.nan, "premium": np.nan, "pnl": np.nan, "roi": np.nan,
                  "settlement": pd.NaT, "expiry": expiry, "iv": iv}
    if not np.isfinite(iv) or iv <= 0:
        return result
    t = days / 365
    d1 = sign * ndtri(settings["abs_delta"])
    strike = spot * np.exp((rate + iv ** 2 / 2) * t - d1 * iv * np.sqrt(t))
    premium = option_mark(spot, strike, iv, rate, days, sign)
    result.update(strike=strike, premium=premium)
    if expiry <= frame.index[-1]:
        j = frame.index.searchsorted(expiry, side="right") - 1
        intrinsic = max(sign * (frame["Close"].iat[j] - strike), 0)
        result.update(settlement=frame.index[j], pnl=100 * (intrinsic - premium), roi=intrinsic / premium - 1)
    return result


def market_groups(frame):
    average = frame["sma200"]
    return np.select([average.isna(), frame.Close > average, frame.Close < average],
                     ["未知", "上方", "下方"], default="等于")


def build_trades(frame, events, cfg):
    clusters = cluster_events(frame.index, events, cfg["cluster_gap"])
    iv_series = (np.log(frame.Close).diff().rolling(cfg["volatility_window"]).std()
                 * np.sqrt(cfg["annual_sessions"]) * cfg["iv_multiplier"])
    groups = market_groups(frame)
    trades, holds = [], []
    for cluster in clusters:
        i, level = cluster["i"], cluster["level"]
        row = frame.iloc[i]
        sign = -1 if level == "L2" else 1
        opt = option_trade(frame, i, level, iv_series.iat[i], cfg)
        trade = dict(**cluster, **opt, group=groups[i], spot=row.Close)
        trades.append(trade)
        for n in cfg["holds"][level]:
            h = dict(**cluster, group=groups[i], n=n, ret=np.nan, directional=np.nan,
                     mae=np.nan, mfe=np.nan, option_pnl=np.nan, option_roi=np.nan)
            if i + n < len(frame):
                window = frame.iloc[i + 1:i + n + 1]
                last = window.iloc[-1]
                up = max(0, window.High.max() / row.Close - 1)
                down = max(0, 1 - window.Low.min() / row.Close)
                raw = last.Close / row.Close - 1
                h.update(ret=raw, directional=sign * raw, mae=up if sign < 0 else down,
                         mfe=down if sign < 0 else up)
                if np.isfinite(opt["premium"]):
                    remaining = (opt["expiry"] - window.index[-1]).days
                    if remaining <= 0:
                        h["option_pnl"] = opt["pnl"]
                    else:
                        mark = option_mark(last.Close, opt["strike"], opt["iv"], cfg["annual_rate"], remaining, sign)
                        h["option_pnl"] = 100 * (mark - opt["premium"])
                    h["option_roi"] = h["option_pnl"] / (100 * opt["premium"])
            holds.append(h)
    return trades, holds


def benchmark(frame, rows, cfg, rng):
    """Match the number of completed trades in each entry year and SMA200 group."""
    n = rows[0]["n"]
    sign = -1 if rows[0]["level"] == "L2" else 1
    returns = (frame.Close.shift(-n) / frame.Close - 1).to_numpy() * sign
    return matched_percentiles(frame, rows, returns, "directional", cfg["simulations"], rng)


def matched_percentiles(frame, rows, returns, field, draws, rng):
    groups = market_groups(frame)
    counts = {}
    for row in rows:
        key = (frame.index[row["i"]].year, row["group"])
        counts[key] = counts.get(key, 0) + 1
    wins, means = np.zeros(draws), np.zeros(draws)
    for (year, group), size in counts.items():
        pool = returns[(frame.index.year == year) & (groups == group) & np.isfinite(returns)]
        for j in range(draws):
            sample = rng.choice(pool, size=size, replace=False)
            wins[j] += (sample > 0).sum()
            means[j] += sample.sum()
    actual = np.array([r[field] for r in rows])
    def percentile(samples, value):
        tied = np.isclose(samples, value, atol=1e-12, rtol=0)
        return ((samples < value) & ~tied).mean() + tied.mean() / 2
    return percentile(wins, (actual > 0).sum()), percentile(means, actual.sum())


def option_stats(rows, field="roi"):
    roi = np.array([r[field] for r in rows if np.isfinite(r[field])])
    wins, losses = roi[roi > 0], roi[roi < 0]
    return len(roi), (roi > 0).mean() if len(roi) else np.nan, (
        wins.mean() / -losses.mean() if len(wins) and len(losses) else np.nan)
