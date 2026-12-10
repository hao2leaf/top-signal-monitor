import numpy as np
import pandas as pd
import pytest

from mrna_monitor.a_robustness import (
    SEED,
    contributions,
    paired_bootstrap,
    paired_signals,
    scopes,
    split_row,
)


def example():
    days = pd.to_datetime(["2022-12-30", "2023-01-04", "2026-08-07", "2026-11-20"])
    candidates = [{"signal": d} for d in days]
    # USD costs and P&L; the first campaign liquidates across the sample boundary.
    books = {
        "Baseline": [
            (0, "信号仓", 100, 40),
            (0, "补仓", 50, -10),
            (1, "信号仓", 80, -20),
            (2, "信号仓", 10, 60),
        ],
        "A1": [(0, "信号仓", 100, 60), (1, "信号仓", 80, -20), (2, "信号仓", 10, 60)],
        "A2": [(0, "信号仓", 100, 30), (2, "信号仓", 20, 10)],
    }
    results = {}
    for name, fills in books.items():
        rows = []
        for j, role, cost, pnl in fills:
            end = days[j] + pd.Timedelta(days=5)
            rows.append(
                {
                    "signal": days[j],
                    "leg": role,
                    "debit": cost / 100,
                    "pnl_usd": pnl,
                    "asof_pnl": pnl,
                    "exit": end,
                    "equity_changes": {
                        days[j] + pd.Timedelta(days=3): -50.0,
                        end: pnl + 50.0,
                    },
                }
            )
        active = {r["signal"] for r in rows}
        audit = [
            {
                "signal": d,
                "accepted": d in active,
                "action": "接纳" if d in active else "冷却期",
            }
            for d in days
        ]
        results[name] = rows, audit
    return paired_signals(candidates, results, 100), results


def test_per_signal_differences_reconcile_to_the_independent_leg_ledgers():
    table, runs = example()
    direct = {key: sum(p["pnl_usd"] for p in rows) for key, (rows, _) in runs.items()}
    for name in ("A1", "A2"):
        assert table[name.lower() + "_minus_baseline_usd"].sum() == pytest.approx(
            direct[name] - direct["Baseline"]
        )
    assert len(table) == 4
    missed = table.loc["2023-01-04"]
    assert (
        not missed.a2_entered
        and missed.a2_pnl_usd == 0
        and missed.a2_entry_reason == "冷却期"
    )
    assert (
        table.loc["2022-12-30", "baseline_added"]
        and not table.loc["2022-12-30", "a1_added"]
    )
    outcome = contributions(table)
    assert (
        outcome["positive"],
        outcome["negative"],
        outcome["zero"],
        outcome["needed"],
    ) == (1, 0, 3, 1)


def test_bootstrap_is_reproducible_paired_and_reweights_capital_for_each_draw():
    table, _ = example()
    reps = 512
    first = paired_bootstrap(table, "full", reps, SEED)
    pd.testing.assert_frame_equal(
        first, paired_bootstrap(table.iloc[::-1], "full", reps, SEED)
    )
    # Independent scalar calculation consumes the same draws. Preserve all-zero dollar samples.
    rng = np.random.default_rng(SEED)
    cash, roi = [], []
    capital = table[["baseline_capital_usd", "a1_capital_usd"]].to_numpy()
    pnl = table[["baseline_pnl_usd", "a1_pnl_usd"]].to_numpy()
    for _ in range(reps):
        ix = rng.integers(len(table), size=len(table))
        base, alt = sum(pnl[i] for i in ix)
        spent, other = sum(capital[i] for i in ix)
        cash.append(alt - base)
        if spent and other:
            roi.append(100 * (alt / other - base / spent))
    assert len(roi) < reps
    subset = first[first.strategy.eq("A1")].set_index("statistic")
    for key, vals in (("net_pnl_difference", cash), ("total_roi_difference", roi)):
        row = subset.loc[key]
        assert row.valid_draws == len(vals)
        assert row.bootstrap_mean == pytest.approx(np.mean(vals))
        assert [row.ci95_low, row.ci95_high] == pytest.approx(
            np.percentile(vals, [2.5, 97.5])
        )
        assert row.p_gt_zero == pytest.approx(np.mean(np.asarray(vals) > 0))
    assert subset.loc["total_roi_difference", "point_estimate"] == pytest.approx(
        100 * (100 / 190 - 70 / 240)
    )


def test_exclusions_recompute_denominators_and_attribute_cross_year_legs_to_the_signal():
    table, runs = example()
    parts = scopes(table)
    assert len(parts["oos"]) == 3 and len(parts["oos_ex_aug07"]) == 2
    train = split_row(parts["train"], "Baseline", runs["Baseline"][0], "train")
    assert (train["contracts"], train["capital_usd"], train["net_pnl_usd"]) == (
        2,
        150,
        30,
    )
    assert (
        train["marked_max_drawdown_usd"] == 100
        and train["realized_max_drawdown_usd"] == 0
    )
    assert pd.isna(train["loo_min_roi"]) and train["loo_removed_dates"] == ""
    row = split_row(table, "Baseline", runs["Baseline"][0], "full")
    assert row["ex_aug07_roi"] == pytest.approx(10 / 230)
    assert row["ex_top2_roi"] == pytest.approx(-20 / 80)
    assert row["loo_min_roi"] == pytest.approx(10 / 230)
    assert row["loo_removed_dates"] == "2026-08-07"
