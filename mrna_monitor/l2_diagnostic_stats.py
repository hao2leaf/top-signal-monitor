"""L2 outcomes, Wilson intervals, matched controls and retrospective peak scoring."""

from statistics import NormalDist

import numpy as np
import pandas as pd

from .l2_diagnostic import CODES, HORIZONS, SCENARIOS

Z95 = NormalDist().inv_cdf(0.975)
RATES = ("valid_high", "valid_prior20", "down10", "down20")
EXCURSIONS = ("fall", "rise", "drawdown", "runup")
PEAK_SIDE = 60
ALERT_RADIUS = 10
ANCHORS = {
    "2021年8月": ("2021-08-01", "2021-08-31"),
    "2024年5–6月": ("2024-05-01", "2024-06-30"),
}
MONTHS = {
    "2024年5月单列": ("2024-05-01", "2024-05-31"),
    "2024年6月单列": ("2024-06-01", "2024-06-30"),
}


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    z2 = Z95**2
    denom = 1 + z2 / n
    mid = (p + z2 / (2 * n)) / denom
    half = Z95 * np.sqrt(p * (1 - p) / n + z2 / (4 * n**2)) / denom
    return (0.0 if k == 0 else mid - half, 1.0 if k == n else mid + half)


def rate_stats(values, key):
    v = pd.Series(values, dtype=float).dropna()
    k, n = int(v.sum()), len(v)
    low, high = wilson(k, n)
    return {
        f"{key}_k": k,
        f"{key}_n": n,
        key: k / n if n else np.nan,
        f"{key}_lo": low,
        f"{key}_hi": high,
    }


def outcomes(frame, periods):
    records = []
    for split, (start, end) in periods.items():
        bars = frame.loc[start:end]
        highs, lows, closes = (bars[c].to_numpy() for c in ("High", "Low", "Close"))
        for i, (day, bar) in enumerate(bars.iterrows()):
            outcome = {
                "split": split,
                "date": day,
                "year": day.year,
                "trend": bar.trend,
            }
            for n in HORIZONS:
                if i + n >= len(bars):
                    continue
                future = slice(i + 1, i + n + 1)
                hh, ll, cc = highs[future], lows[future], closes[future]
                outcome[f"down{n}"] = float(cc[-1] < bar.Close)
                if n == 10:
                    outcome["valid_high"] = float(cc.max() <= bar.High)
                    if np.isfinite(bar.high20_prev):
                        outcome["valid_prior20"] = float(cc.max() <= bar.high20_prev)
                if np.isfinite(bar.atr14) and bar.atr14 > 0:
                    outcome[f"fall{n}"] = max(0, bar.Close - ll.min()) / bar.atr14
                    outcome[f"rise{n}"] = max(0, hh.max() - bar.Close) / bar.atr14
                    prior_high = np.maximum.accumulate(np.r_[bar.Close, hh[:-1]])
                    prior_low = np.minimum.accumulate(np.r_[bar.Close, ll[:-1]])
                    outcome[f"drawdown{n}"] = (
                        max(0, (prior_high - ll).max()) / bar.atr14
                    )
                    outcome[f"runup{n}"] = max(0, (hh - prior_low).max()) / bar.atr14
            records.append(outcome)
    result = pd.DataFrame(records).set_index("date")
    keys = [*RATES, *(f"{name}{n}" for n in HORIZONS for name in EXCURSIONS)]
    return result.reindex(columns=["split", "year", "trend", *keys])


def cluster_marks(events, index, gap):
    parts = []
    for _, group in events.groupby("scenario", sort=False):
        g = group.sort_values("date").copy()
        pos = index.get_indexer(g.date)
        if (pos < 0).any() or (np.diff(pos) <= 0).any():
            raise ValueError("Duplicate or missing signal date")
        g["head"] = np.r_[True, np.diff(pos) > gap]
        g["cluster"] = g.date.where(g["head"]).ffill()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def summarize(rows):
    result = {"events": len(rows)}
    for field in RATES:
        result.update(rate_stats(rows[field], field))
    for n in HORIZONS:
        for stat in EXCURSIONS:
            key = f"{stat}{n}"
            v = rows[key].dropna()
            result.update(
                {
                    key + "_n": len(v),
                    key + "_avg": v.mean(),
                    key + "_med": v.median(),
                    key + "_max": v.max(),
                }
            )
    return result


def group_statistics(events, periods):
    results = []
    base = events[events.scenario == "base"]
    for split in periods:
        original = base[base.split == split]
        for unit, rows in (
            ("事件", original),
            ("簇首", original.loc[original["head"]]),
        ):

            def add(kind, label, selected, basis="新报代码", *, split=split, unit=unit):
                results.append(
                    dict(
                        split=split,
                        unit=unit,
                        basis=basis,
                        kind=kind,
                        label=label,
                        **summarize(selected),
                    )
                )

            add("总体", "全部", rows)
            for entry in ("ARMED", "仅近高点"):
                add("入口", entry, rows[rows.entry == entry])
            for basis, field in (("新报代码", "codes"), ("当日全部命中", "raw_codes")):
                code_set = rows[field]
                multi = code_set.str.contains("+", regex=False)
                add("组合汇总", "任意多项", rows[multi], basis)
                for code in CODES:
                    add("单项", code, rows[code_set.eq(code)], basis)
                    contains = code_set.str.split("+", regex=False).map(
                        lambda c, code=code: code in c
                    )
                    add("含该项的组合", code, rows[multi & contains], basis)
                for combo in sorted(
                    base.loc[base[field].str.contains("+", regex=False), field].unique()
                ):
                    add("精确组合", combo, rows[code_set.eq(combo)], basis)
    return pd.DataFrame(results)


def random_reference(pool, signals, draws, seed):
    metrics = ["valid_high", "valid_prior20"]
    eligible = pool.dropna(subset=metrics)
    targets = signals.dropna(subset=metrics)
    if targets.empty:
        return [], []
    sample_totals = np.zeros((draws, len(metrics)), dtype=int)
    expected = np.zeros(len(metrics))
    strata = []
    rng = np.random.default_rng(seed)
    for (year, trend), group in targets.groupby(["year", "trend"], sort=True):
        possible = eligible[(eligible.year == year) & (eligible.trend == trend)]
        y = possible[metrics].to_numpy(dtype=int)
        if len(y) < len(group):
            raise ValueError("Insufficient matched controls")
        expected += y.mean(axis=0) * len(group)
        for j in range(draws):
            sample_totals[j] += y[
                rng.choice(len(y), size=len(group), replace=False)
            ].sum(axis=0)
        for key in metrics:
            strata.append(
                dict(
                    year=year,
                    trend=trend,
                    metric=key,
                    target=len(group),
                    **rate_stats(possible[key], "pool"),
                )
            )
    records = []
    for j, key in enumerate(metrics):
        n = len(targets)
        counts = sample_totals[:, j]
        k = int(targets[key].sum())
        baseline_lo, baseline_hi = wilson(int(counts[0]), n)
        pctl = ((counts < k).sum() + 0.5 * (counts == k).sum()) / draws
        records.append(
            dict(
                metric=key,
                **rate_stats(targets[key], "observed"),
                reference=expected[j] / n,
                mc_mean=counts.mean() / n,
                mc_lo=np.quantile(counts / n, 0.025),
                mc_hi=np.quantile(counts / n, 0.975),
                percentile=pctl,
                first_k=int(counts[0]),
                first_n=n,
                first_lo=baseline_lo,
                first_hi=baseline_hi,
            )
        )
    return records, strata


def peak_catalog(frame, periods):
    catalog = []
    h = frame.High.to_numpy()
    for split, (start, end) in periods.items():
        primary = {}
        for i in range(PEAK_SIDE, len(frame) - PEAK_SIDE):
            d = frame.index[i]
            if d < start or frame.index[i + PEAK_SIDE] > end:
                continue
            block = h[i - PEAK_SIDE : i + PEAK_SIDE + 1]
            if h[i] == block.max() and np.count_nonzero(block == h[i]) == 1:
                primary[d] = ["双侧60日峰"]
        for label, (lo, hi) in ANCHORS.items():
            sample = frame.loc[lo:hi]
            if (
                not sample.empty
                and start <= sample.index[0]
                and sample.index[-1] <= end
            ):
                primary.setdefault(sample.High.idxmax(), []).append(label)
        for d, labels in sorted(primary.items()):
            catalog.append(
                {
                    "split": split,
                    "peak": d,
                    "high": frame.at[d, "High"],
                    "tag": "、".join(labels),
                    "main": True,
                }
            )
        for label, (lo, hi) in MONTHS.items():
            sample = frame.loc[lo:hi]
            if (
                not sample.empty
                and start <= sample.index[0]
                and sample.index[-1] <= end
            ):
                d = sample.High.idxmax()
                catalog.append(
                    {
                        "split": split,
                        "peak": d,
                        "high": frame.at[d, "High"],
                        "tag": label,
                        "main": False,
                    }
                )
    return pd.DataFrame(catalog)


def peak_matches(frame, events, peaks):
    out = []
    index = frame.index
    for peak in peaks.to_dict("records"):
        pivot = index.get_loc(peak["peak"])
        for name in SCENARIOS:
            group = events[(events.scenario == name) & (events.split == peak["split"])]
            pos = index.get_indexer(group.date)
            nearby = pos[np.abs(pos - pivot) <= ALERT_RADIUS]
            post = nearby[nearby >= pivot]
            first = int(nearby.min()) if len(nearby) else None
            out.append(
                dict(
                    **peak,
                    scenario=name,
                    alert=index[first] if first is not None else pd.NaT,
                    delay=first - pivot if first is not None else np.nan,
                    post_delay=post.min() - pivot if len(post) else np.nan,
                    nearby=",".join(index[nearby].strftime("%Y-%m-%d")),
                )
            )
    return pd.DataFrame(out)


def comparisons(events, hits, index, periods):
    out = []
    for split in periods:
        sample = events[events.split == split]
        baseline = sample[sample.scenario == "base"].groupby("swing").date.min()
        peaks = hits[hits.main & (hits.split == split)]
        base_delay = peaks.loc[peaks.scenario == "base"].set_index("peak").delay
        for name in SCENARIOS:
            signals = sample[sample.scenario == name]
            dates = signals.groupby("swing").date.min()
            common = baseline.index.intersection(dates.index)
            diff = index.get_indexer(dates[common]) - index.get_indexer(
                baseline[common]
            )
            p = peaks[peaks.scenario == name].set_index("peak")
            deltas = (p.delay - base_delay).dropna()
            for unit, rows in (("事件", signals), ("簇首", signals[signals["head"]])):
                out.append(
                    dict(
                        split=split,
                        scenario=name,
                        unit=unit,
                        clusters=int(signals["head"].sum()),
                        **summarize(rows),
                        **rate_stats(p.delay.notna(), "peak_capture"),
                        mean_delay=p.delay.mean(),
                        post_n=int(p.post_delay.count()),
                        post_mean=p.post_delay.mean(),
                        paired_peak_n=len(deltas),
                        paired_peak_shift=deltas.mean(),
                        common_waves=len(common),
                        wave_shift=np.mean(diff) if len(diff) else np.nan,
                        missed=",".join(p.index[p.delay.isna()].strftime("%Y-%m-%d")),
                        newly_missed=",".join(
                            p.index[p.delay.isna() & base_delay.notna()].strftime(
                                "%Y-%m-%d"
                            )
                        ),
                    )
                )
    return pd.DataFrame(out)
