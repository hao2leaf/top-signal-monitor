"""Historical equity signals and matched return statistics."""
import numpy as np
import pandas as pd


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


def market_groups(frame):
    average = frame["sma200"]
    return np.select([average.isna(), frame.Close > average, frame.Close < average],
                     ["未知", "上方", "下方"], default="等于")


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
