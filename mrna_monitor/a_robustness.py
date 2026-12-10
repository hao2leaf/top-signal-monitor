"""Offline matched-signal comparison of the three frozen MRNA call strategies."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import fields
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .variant_calls import Market, Variant, simulate
from .variant_metrics import drawdown
from .variant_study import check_baseline, read_inputs, write_csv

START = pd.Timestamp("2020-01-01")
OOS = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2026-12-09")
EXCLUDE = pd.Timestamp("2026-08-07")
SEED, DRAWS = 20261210, 10_000
KEYS = {
    "Baseline": "Baseline_timed",
    "A1": "A_legacy_strike_mult1p03_stopatr_addstop",
    "A2": "A_legacy_strike_mult1p03_stopatr_addstop_sma20",
}
SCOPES = ("full", "train", "oos", "oos_ex_aug07")


def frozen_cases(archive):
    selections = pd.read_csv(archive / "selection.csv").query(
        "selection == '训练邻域稳健'"
    )
    selected = selections.set_index("label", verify_integrity=True)["parameter"]
    grid = pd.read_csv(archive / "grid.csv", keep_default_na=False).set_index(
        "parameter", verify_integrity=True
    )
    result = {}
    for name, key in KEYS.items():
        if selected.at[name] != key:
            raise ValueError(f"Archived selection has changed for {name}")
        row = grid.loc[key]
        case = Variant(**{f.name: row.at[f.name] for f in fields(Variant)})
        if case.key != key:
            raise ValueError(f"Archived settings disagree with {key}")
        result[name] = case
    return result


def check_fills(rows, archive_path):
    dates = ["entry", "exit", "expiry", "sell_signal"]
    numbers = [
        "entry_spot",
        "strike",
        "entry_mid",
        "entry_slip",
        "debit",
        "exit_mid",
        "exit_slip",
        "proceeds",
        "roi",
        "pnl_usd",
        "asof_pnl",
    ]
    frozen = (
        pd.read_csv(archive_path, parse_dates=["signal", *dates])
        .set_index(["signal", "leg"])
        .sort_index()
    )
    actual = pd.DataFrame(rows).set_index(["signal", "leg"]).sort_index()
    pd.testing.assert_index_equal(actual.index, frozen.index)
    for col in dates:
        pd.testing.assert_series_equal(
            pd.to_datetime(actual[col]), frozen[col], check_dtype=False
        )
    pd.testing.assert_frame_equal(
        actual[["reason", "status"]], frozen[["reason", "status"]], check_dtype=False
    )
    np.testing.assert_allclose(
        actual[numbers], frozen[numbers], rtol=1e-9, atol=1e-7, equal_nan=True
    )


def check_frozen_decisions(results, archive):
    ledger = pd.read_csv(
        archive / "decisions.csv", keep_default_na=False, parse_dates=["signal"]
    )
    for name, (_, audit) in results.items():
        stored = (
            ledger[ledger.parameter.eq(KEYS[name])]
            .set_index("signal", verify_integrity=True)
            .sort_index()
        )
        current = (
            pd.DataFrame(audit).set_index("signal", verify_integrity=True).sort_index()
        )
        pd.testing.assert_index_equal(stored.index, current.index)
        for col in ("accepted", "action", "add_action"):
            pd.testing.assert_series_equal(
                current[col].fillna(""), stored[col], check_dtype=False
            )


def replay_cost(frame, candidates, cfg, cases, multiple):
    # Both branches of max(premium * 0.05, 0.10) scale before any closing decisions.
    settings = deepcopy(cfg)
    pricing = settings["path_study"]
    pricing["slip_fraction"] *= multiple
    pricing["slip_min"] *= multiple
    market = Market(frame, settings, pricing["primary_iv"])
    v = settings["backtest"]["variants"]
    results = {}
    for name, case in cases.items():
        if name == "Baseline":
            rows, audit = check_baseline(
                market, case, candidates, v["reference_legs"], primary=(multiple == 1)
            )
        else:
            rows, audit = simulate(market, case, candidates)
        if multiple == 1:
            check_fills(rows, Path(v["output"]) / (case.key + ".csv"))
        results[name] = rows, audit
    return results


def paired_signals(candidates, runs, shares):
    dates = pd.DatetimeIndex(
        [e["signal"] for e in candidates], name="signal_date"
    ).sort_values()
    if not dates.is_unique:
        raise ValueError("Expected unique candidate dates")
    table = pd.DataFrame(index=dates)
    table["split"] = np.where(dates < OOS, "train", "oos")
    for name in KEYS:
        rows, decisions = runs[name]
        audits = {d["signal"]: d for d in decisions}
        legs = defaultdict(list)
        for p in rows:
            legs[p["signal"]].append(p)
        if (
            len(audits) != len(decisions)
            or set(audits) != set(dates)
            or not set(legs).issubset(audits)
        ):
            raise ValueError(
                f"{name} decisions and fills must be keyed to the frozen candidates"
            )
        records = []
        for day in dates:
            held = legs[day]
            decision = audits[day]
            if held and not decision["accepted"]:
                raise ValueError(f"Unexpected opening fill for skipped {day}")
            added = any(p["leg"] == "补仓" for p in held)
            if held:
                entry_reason = "已入场"
                add_reason = decision.get(
                    "add_action", "已补仓" if added else "当期无补仓成交"
                )
            else:
                entry_reason = decision["action"]
                add_reason = "未入场"
            records.append(
                {
                    "entered": bool(held),
                    "added": added,
                    "entry_reason": entry_reason,
                    "add_reason": add_reason,
                    "contracts": len(held),
                    "open_contracts": sum(p["exit"] is None for p in held),
                    "capital_usd": fsum(p["debit"] * shares for p in held),
                    "pnl_usd": fsum(p["asof_pnl"] for p in held),
                }
            )
        table = table.join(
            pd.DataFrame(records, index=dates).add_prefix(name.lower() + "_")
        )
    for name in ("a1", "a2"):
        table[name + "_minus_baseline_usd"] = (
            table[name + "_pnl_usd"] - table["baseline_pnl_usd"]
        )
    return table


def scopes(table):
    inside = table.loc[START:END]
    after = inside.loc[OOS:]
    return {
        "full": inside,
        "train": inside[inside.index < OOS],
        "oos": after,
        "oos_ex_aug07": after.drop(index=EXCLUDE, errors="ignore"),
    }


def cash_total(table, name):
    prefix = name.lower()
    return fsum(table[prefix + "_pnl_usd"]), fsum(table[prefix + "_capital_usd"])


def ratio(net, paid):
    return net / paid if paid > 0 else np.nan


def leave_one_out(table, name):
    pnl, capital = cash_total(table, name)
    prefix = name.lower()
    rest = capital - table[prefix + "_capital_usd"]
    return (pnl - table[prefix + "_pnl_usd"]).div(rest.where(rest > 0))


def split_row(table, name, legs, sample):
    pref = name.lower()
    net, cost = cash_total(table, name)
    no_day_net, no_day_cost = cash_total(
        table.drop(index=EXCLUDE, errors="ignore"), name
    )
    pnls = table[pref + "_pnl_usd"]
    # Stable ties are resolved by signal date, which is already in ascending order.
    top = pnls[pnls > 0].sort_values(ascending=False, kind="stable").head(2).index
    trimmed_net, trimmed_cost = cash_total(table.drop(index=top), name)
    loo = leave_one_out(table, name)
    worst = loo.min()
    tied = loo.index[np.isclose(loo, worst, rtol=0, atol=1e-12)]
    realized, marked = defaultdict(float), defaultdict(float)
    for p in legs:
        if p["signal"] not in table.index:
            continue
        if p["exit"] is not None:
            realized[p["exit"]] += p["pnl_usd"]
        for day, delta in p["equity_changes"].items():
            marked[day] += delta
    entered = table[pref + "_entered"]
    closed = entered & table[pref + "_open_contracts"].eq(0)
    winners = int((pnls[closed] > 0).sum())
    return {
        "sample": sample,
        "strategy": name,
        "candidates": len(table),
        "entries": int(entered.sum()),
        "adds": int(table[pref + "_added"].sum()),
        "contracts": int(table[pref + "_contracts"].sum()),
        "settled_signals": int(closed.sum()),
        "open_contracts": int(table[pref + "_open_contracts"].sum()),
        "wins": winners,
        "win_rate": ratio(winners, int(closed.sum())),
        "net_pnl_usd": net,
        "capital_usd": cost,
        "total_roi": ratio(net, cost),
        "ex_aug07_pnl_usd": no_day_net,
        "ex_aug07_capital_usd": no_day_cost,
        "ex_aug07_roi": ratio(no_day_net, no_day_cost),
        "ex_top2_dates": ",".join(top.strftime("%Y-%m-%d")),
        "ex_top2_pnl_usd": trimmed_net,
        "ex_top2_capital_usd": trimmed_cost,
        "ex_top2_roi": ratio(trimmed_net, trimmed_cost),
        "loo_min_roi": worst,
        "loo_removed_dates": ",".join(tied.strftime("%Y-%m-%d")),
        "realized_max_drawdown_usd": drawdown(realized),
        "marked_max_drawdown_usd": drawdown(marked),
    }


def contributions(paired):
    # Ignore machine roundoff many orders below one cent, retaining unrounded amounts.
    diff = paired["a1_minus_baseline_usd"].mask(
        paired["a1_minus_baseline_usd"].abs() < 1e-8, 0.0
    )
    total = fsum(diff)
    order = diff.abs().sort_values(ascending=False, kind="stable").index[:2]
    winners = diff[diff > 0].sort_values(ascending=False, kind="stable")
    required = (
        next(
            (i for i, paid in enumerate(winners.cumsum(), 1) if total - paid <= 1e-8),
            None,
        )
        if total > 0
        else None
    )
    return {
        "positive": int((diff > 0).sum()),
        "negative": int((diff < 0).sum()),
        "zero": int((diff == 0).sum()),
        "total": total,
        "top": diff.loc[order],
        "remaining": fsum(diff.drop(order)),
        "needed": required,
    }


def paired_bootstrap(table, sample, n_draws=DRAWS, seed=SEED):
    if table.empty or n_draws < 1 or not table.index.is_unique:
        raise ValueError(
            "Bootstrap needs distinct signal rows and a positive draw count"
        )
    ordered = table.sort_index()
    prefix = [name.lower() for name in KEYS]
    pnl = ordered[[k + "_pnl_usd" for k in prefix]].to_numpy(dtype=float)
    capital = ordered[[k + "_capital_usd" for k in prefix]].to_numpy(dtype=float)
    n = len(ordered)
    picks = np.random.default_rng(seed).integers(0, n, size=(n_draws, n))
    sampled_pnl, sampled_cost = pnl[picks].sum(axis=1), capital[picks].sum(axis=1)
    observed_pnl, observed_cost = pnl.sum(axis=0), capital.sum(axis=0)
    result = []
    for j, name in enumerate(KEYS):
        if name == "Baseline":
            continue
        # Sum paired cash differences directly so identical trades cancel exactly.
        difference = pnl[:, j] - pnl[:, 0]
        valid = (sampled_cost[:, j] > 0) & (sampled_cost[:, 0] > 0)
        change = 100 * (
            sampled_pnl[valid, j] / sampled_cost[valid, j]
            - sampled_pnl[valid, 0] / sampled_cost[valid, 0]
        )
        point = 100 * (
            ratio(observed_pnl[j], observed_cost[j])
            - ratio(observed_pnl[0], observed_cost[0])
        )
        for stat, unit, estimate, values, eps in (
            (
                "net_pnl_difference",
                "USD",
                fsum(difference),
                difference[picks].sum(axis=1),
                1e-8,
            ),
            ("total_roi_difference", "percentage_points", point, change, 1e-10),
        ):
            values = np.where(np.abs(values) < eps, 0.0, values)
            low, high = (
                np.percentile(values, [2.5, 97.5], method="linear")
                if len(values)
                else (np.nan, np.nan)
            )
            result.append(
                {
                    "sample": sample,
                    "strategy": name,
                    "reference": "Baseline",
                    "statistic": stat,
                    "unit": unit,
                    "candidates": n,
                    "resamples": n_draws,
                    "seed": seed,
                    "valid_draws": len(values),
                    "zero_capital_draws_excluded": n_draws - len(values),
                    "point_estimate": estimate,
                    "bootstrap_mean": float(values.mean()) if len(values) else np.nan,
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_gt_zero": float((values > 0).mean()) if len(values) else np.nan,
                }
            )
    return pd.DataFrame(result)


def analyze():
    cfg = load_config()
    v = cfg["backtest"]["variants"]
    archive = Path(v["output"])
    cases = frozen_cases(archive)
    frame, candidates, _ = read_inputs(cfg)
    if (
        len(candidates) != 20
        or frame.index[-1] != END
        or cfg["path_study"]["primary_iv"] != 1.2
    ):
        raise ValueError("Expected the frozen 20-candidate, 2026-12-09, IV×1.2 study")
    stress = []
    for multiple in (1, 2, 3):
        runs = replay_cost(frame, candidates, cfg, cases, multiple)
        if multiple == 1:
            check_frozen_decisions(runs, archive)
        matched = paired_signals(candidates, runs, v["contract_shares"])
        for strategy in KEYS:
            row = split_row(matched, strategy, runs[strategy][0], "full")
            stress.append(
                {
                    "slippage_multiple": multiple,
                    "strategy": strategy,
                    **{
                        k: row[k]
                        for k in (
                            "entries",
                            "adds",
                            "contracts",
                            "open_contracts",
                            "net_pnl_usd",
                            "capital_usd",
                            "total_roi",
                            "ex_aug07_pnl_usd",
                            "ex_aug07_capital_usd",
                            "ex_aug07_roi",
                        )
                    },
                }
            )
        if multiple == 1:
            primary, original_runs = matched, runs
    partitions = scopes(primary)
    metrics = pd.DataFrame(
        [
            split_row(t, k, original_runs[k][0], s)
            for s, t in partitions.items()
            for k in KEYS
        ]
    )
    bootstrap = pd.concat(
        [paired_bootstrap(partitions[s], s) for s in ("full", "oos")], ignore_index=True
    )
    for strategy in KEYS:
        for sample, part in partitions.items():
            primary[strategy.lower() + "_loo_roi_" + sample] = leave_one_out(
                part, strategy
            )
    slip = pd.DataFrame(stress)
    for metric in ("net_pnl_usd", "total_roi", "ex_aug07_roi"):
        slip["rank_" + metric] = (
            slip.groupby("slippage_multiple")[metric]
            .rank(ascending=False, method="min")
            .astype(int)
        )
    return primary, metrics, bootstrap, slip


def main():
    from .a_robustness_report import write_report

    paired, metrics, bootstrap, slippage = analyze()
    out = Path("reports")
    for filename, table in (
        ("per_signal_diff.csv", paired.reset_index()),
        ("split_metrics.csv", metrics),
        ("bootstrap_results.csv", bootstrap),
        ("slippage_sensitivity.csv", slippage),
    ):
        write_csv(out / filename, table)
    write_report(out, paired, metrics, bootstrap, slippage)


if __name__ == "__main__":
    main()
