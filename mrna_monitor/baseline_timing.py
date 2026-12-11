"""Underlying-only, fixed-date L3 timing diagnostics."""

import numpy as np
import pandas as pd

START = pd.Timestamp("2020-01-01")
OOS = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2026-12-09")
SEED, DRAWS = 20261210, 10_000

HORIZONS = (5, 10, 20, 40, 60)


def midrank(values, point):
    """Empirical percentile, splitting ties equally (0 to 100)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values) or not np.isfinite(point):
        return np.nan
    tied = np.isclose(values, point, rtol=0, atol=1e-12)
    return 100 * (np.mean((values < point) & ~tied) + 0.5 * tied.mean())


def forward_bars(frame, horizon):
    """Signal close to the Nth following close, with subsequent daily extremes."""
    entry = frame.Close
    target = entry.shift(-horizon)
    high = frame.High.rolling(horizon).max().shift(-horizon)
    low = frame.Low.rolling(horizon).min().shift(-horizon)
    return pd.DataFrame(
        {
            "end_date": frame.index.to_series().shift(-horizon),
            "signal_close": entry,
            "end_close": target,
            "forward_return": target / entry - 1,
            "stock_mfe": (high / entry - 1).clip(lower=0),
            "stock_mae": (low / entry - 1).clip(upper=0),
        }
    )


def random_metrics(pool, observed, rng, draws):
    """Uniform distinct start dates per group, matching observable/censored counts."""
    n_ok = int(observed.notna().sum())
    n_missing = len(observed) - n_ok
    eligible = pool.dropna().to_numpy()
    censored = pool[pool.isna()].to_numpy()
    if len(eligible) < n_ok or len(censored) < n_missing:
        raise ValueError("Insufficient dates for the observed follow-up pattern")
    if not n_ok:
        return {}
    samples = np.empty((draws, len(observed)))
    for row in samples:
        row[:n_ok] = rng.choice(eligible, n_ok, replace=False)
        if n_missing:
            # The sampled dates are different; all of their returns are unobserved.
            row[n_ok:] = rng.choice(censored, n_missing, replace=False)
    valid = samples[:, :n_ok]
    actual = observed.dropna().to_numpy()
    result = {}
    for name, value, dist in [
        ("mean", actual.mean(), valid.mean(axis=1)),
        ("median", np.median(actual), np.median(valid, axis=1)),
        ("up_rate", np.mean(actual > 0), np.mean(valid > 0, axis=1)),
    ]:
        result[name] = value
        result[name + "_random_percentile"] = midrank(dist, value)
        result[name + "_random_p025"], result[name + "_random_p975"] = np.quantile(
            dist, [0.025, 0.975]
        )
    return result


def analyze_timing(frame, signals, draws=DRAWS, seed=SEED, horizons=HORIZONS):
    frame = frame.loc[:END]
    dates = pd.DatetimeIndex(signals).sort_values()
    if (
        dates.has_duplicates
        or not dates.isin(frame.index).all()
        or (dates < START).any()
    ):
        raise ValueError(
            "Expected unique, observable signal dates in the diagnostic window"
        )
    rng = np.random.default_rng(seed)
    detail, summary = [], []
    for n in horizons:
        forwards = forward_bars(frame, n).loc[START:END]
        for label, mask in [
            ("train", forwards.index < OOS),
            ("oos", forwards.index >= OOS),
        ]:
            population = forwards.loc[mask]
            actual = population.loc[population.index.intersection(dates)].copy()
            actual["observed_sessions"] = np.minimum(
                n, len(frame) - 1 - frame.index.get_indexer(actual.index)
            )
            actual["complete"] = actual.forward_return.notna()
            actual = actual.rename_axis("signal_date").reset_index()
            actual.insert(0, "horizon_sessions", n)
            actual.insert(0, "split", label)
            actual.insert(0, "row_type", "signal")
            detail.append(actual)
            observed = actual.forward_return
            summary.append(
                {
                    "row_type": "summary",
                    "split": label,
                    "horizon_sessions": n,
                    "candidate_count": len(actual),
                    "observed_count": int(observed.notna().sum()),
                    "random_draws": draws,
                    "seed": seed,
                    "pool_sessions": len(population),
                    "pool_complete": int(population.forward_return.count()),
                    "unconditional_full_count": int(forwards.forward_return.count()),
                    "unconditional_full_mean": forwards.forward_return.mean(),
                    "unconditional_split_mean": population.forward_return.mean(),
                    **random_metrics(population.forward_return, observed, rng, draws),
                }
            )
    return pd.DataFrame(summary), pd.concat(detail, ignore_index=True)
