"""Entry-open metrics and matched random sessions. Future bars are evaluation only."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from .baseline_timing import midrank
from .rule_trace import END, OOS, START
from .variant_metrics import drawdown

HORIZONS = (5, 10, 20, 40)
SEED = 20261210
DRAWS = 10000


@lru_cache(maxsize=32)
def random_sets(size, n):
    """Floyd sampling, vectorized over independent groups; one date at most once per group."""
    rng = np.random.default_rng(SEED)
    chosen = np.empty((DRAWS, n), dtype=np.int32)
    for j, high in enumerate(range(size - n, size)):
        draw = rng.integers(high + 1, size=DRAWS)
        used = (chosen[:, :j] == draw[:, None]).any(axis=1)
        chosen[:, j] = np.where(used, high, draw)
    return chosen


class EntryMetrics:
    def __init__(self, frame):
        self.frame = frame
        self.random_pool = (
            (frame.Close > frame.sma200) & (frame.distance60 >= 0.08)
        ).shift(1, fill_value=False)
        self.metrics = pd.DataFrame(index=frame.index)
        entry = frame.Open
        self.metrics["bias"] = entry / frame.Close.rolling(21).min().shift(-10) - 1
        prev_atr = frame.atr14.shift(1)
        for h in HORIZONS:
            self.metrics[f"r{h}"] = frame.Close.shift(-h) / entry - 1
            low = frame.Low.rolling(h + 1).min().shift(-h)
            self.metrics[f"mae{h}"] = ((entry - low) / prev_atr).clip(lower=0)
        self.i = pd.Series(np.arange(len(frame)), index=frame.index)
        self.distribution = lru_cache(maxsize=None)(self._distribution)

    def _distribution(self, scope, field, n):
        end = OOS - pd.Timedelta(days=1) if scope == "train" else END
        start = OOS if scope == "oos" else START
        h = int(field.lstrip("rmae")) if field != "bias" else 10
        last_i = self.frame.index.searchsorted(end, side="right") - 1
        pool = (
            self.metrics.loc[
                self.random_pool
                & (self.i + h <= last_i)
                & (self.frame.index.to_series().shift(1) >= start),
                field,
            ]
            .dropna()
            .to_numpy()
        )
        if n > len(pool):
            raise ValueError("Random reference has fewer dates than the signal sample")
        z = pool[random_sets(len(pool), n)]
        return z.mean(axis=1), np.median(z, axis=1), (z > 0).mean(axis=1)

    def summarize(self, days, scope):
        x = self.metrics.reindex(pd.DatetimeIndex(days))
        cutoff = OOS - pd.Timedelta(days=1) if scope == "train" else END
        last_i = self.frame.index.searchsorted(cutoff, side="right") - 1
        scores = []
        out = {}
        for h in HORIZONS:
            valid = self.i.reindex(x.index) + h <= last_i
            y = x.loc[valid, f"r{h}"].dropna()
            out[f"n{h}"] = len(y)
            observed = (y.mean(), y.median(), (y > 0).mean())
            random = (
                self.distribution(scope, f"r{h}", len(y)) if len(y) else ([], [], [])
            )
            for label, value, dist in zip(("mean", "median", "up"), observed, random):
                out[f"{label}{h}"] = value
                rank = midrank(dist, value)
                out[f"pct_{label}{h}"] = rank
                scores.append(rank)
            a = x.loc[valid, f"mae{h}"].dropna()
            out[f"mae_atr_mean{h}"], out[f"mae_atr_median{h}"] = a.mean(), a.median()
            out[f"pct_mae_mean{h}"] = (
                midrank(self.distribution(scope, f"mae{h}", len(a))[0], a.mean())
                if len(a)
                else np.nan
            )
        bias = x.loc[self.i.reindex(x.index) + 10 <= last_i, "bias"].dropna()
        out.update(
            bias_n=len(bias),
            bias_mean=bias.mean(),
            bias_median=bias.median(),
            pct_bias_mean=midrank(
                self.distribution(scope, "bias", len(bias))[0], bias.mean()
            )
            if len(bias)
            else np.nan,
            timing_score=float(np.mean(scores)) if all(np.isfinite(scores)) else np.nan,
        )
        return out


def option_metrics(rows, legs):
    costs = rows.option_cost.sum() if len(rows) else 0.0
    net = rows.option_pnl.sum() if len(rows) else 0.0
    settled = rows[rows.settled.eq(True)] if len(rows) else rows
    pnls = settled.option_pnl if len(settled) else pd.Series(dtype=float)
    changes = defaultdict(float)
    for p in legs:
        if p["signal"] in rows.index:
            for d, value in p["equity_changes"].items():
                changes[d] += value
    return {
        "entries": len(rows),
        "settled": len(settled),
        "contracts": int(rows.contracts.sum()) if len(rows) else 0,
        "open_contracts": sum(
            p["exit"] is None and p["signal"] in rows.index for p in legs
        ),
        "capital": costs,
        "net_pnl": net,
        "realized_pnl": sum(
            p["pnl_usd"]
            for p in legs
            if p["exit"] is not None and p["signal"] in rows.index
        ),
        "roi": net / costs if costs else np.nan,
        "marked_max_dd": drawdown(changes),
        "win_rate": (pnls > 0).mean(),
        "pnl_min": pnls.min(),
        "pnl_p25": pnls.quantile(0.25),
        "pnl_median": pnls.median(),
        "pnl_p75": pnls.quantile(0.75),
        "pnl_max": pnls.max(),
    }
