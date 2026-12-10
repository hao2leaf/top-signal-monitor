"""Reproducible offline comparison of opening-only L3 call variants."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .l2_diagnostic import prepare
from .path_options import add_path_features
from .timed_call_report import TIMED_LEG_FIELDS
from .timed_calls import replay_timed_calls
from .variant_calls import Market, Variant, parameter_grid, simulate
from .variant_metrics import after_sale, neighbor_map, score, signal_totals


def write_csv(path, records, columns=None):
    table = (
        records
        if isinstance(records, pd.DataFrame)
        else pd.DataFrame.from_records(records, columns=columns)
    )
    table.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
        float_format="%.12g",
    )


def read_inputs(cfg):
    v = cfg["backtest"]["variants"]
    frame = add_path_features(prepare(v["prices"], cfg), cfg).loc[: v["as_of"]]
    if frame.index[-1] != pd.Timestamp(v["as_of"]):
        raise ValueError("Missing cutoff-day closing bar")
    stream = pd.read_csv(
        v["candidates"],
        usecols=["signal", "cluster", "codes"],
        parse_dates=["signal", "cluster"],
    ).sort_values("signal")
    if stream.signal.duplicated().any() or not stream.signal.isin(frame.index).all():
        raise ValueError("Duplicate or unobservable L3 signal")
    verified = pd.read_csv(cfg["path_study"]["verified_earnings_csv"])
    verified = verified[verified.symbol == cfg["symbol"]]
    times = pd.read_csv(v["earnings_timing"])
    dates = verified.merge(times, on="date", validate="one_to_one", how="left")
    start = cfg["backtest"]["study"]["train_start"]
    dates = dates[dates.date.between(start, v["as_of"])].sort_values("date")
    quarters = pd.PeriodIndex(pd.to_datetime(dates.date), freq="Q")
    expected = pd.period_range(start, v["as_of"], freq="Q")
    if not set(expected).issubset(quarters) or not dates.timing.eq("before_open").all():
        raise ValueError(
            "Missing or unverified earnings timing in the requested window"
        )
    return frame, stream.to_dict("records"), dates


def check_baseline(m, case, candidates, reference, primary):
    rows, audit = simulate(m, case, candidates)
    stream = [
        {"date": r["signal"], "cluster": r["cluster"], "signals": r["codes"].split(",")}
        for r in candidates
    ]
    original, decisions = replay_timed_calls(m, stream, m.timing)
    if [x["accepted"] for x in audit] != [x["accepted"] for x in decisions]:
        raise ValueError("Cooldown does not match incumbent")

    def columns(records):
        return pd.DataFrame(records).set_index(["signal", "leg"]).sort_index()

    live = columns(original)
    current = columns(rows)

    def match(other):
        pd.testing.assert_index_equal(current.index, other.index)
        for col in ("entry", "exit", "expiry", "sell_signal"):
            pd.testing.assert_series_equal(
                pd.to_datetime(current[col]),
                pd.to_datetime(other[col]),
                check_names=False,
                check_dtype=False,
            )
        for col in (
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
        ):
            np.testing.assert_allclose(current[col], other[col], atol=1e-7, rtol=1e-9)

    match(live)
    if primary:
        archive = pd.read_csv(
            reference, parse_dates=["signal", "entry", "exit", "expiry", "sell_signal"]
        )
        match(archive.set_index(["signal", "leg"]).sort_index())
    return rows, audit


class Evaluation:
    def __init__(self, frame, candidates, earnings, cfg, factor, output):
        self.cfg = cfg
        self.v = cfg["backtest"]["variants"]
        self.market = Market(frame, cfg, factor)
        self.events = candidates
        self.earnings = earnings.date.tolist()
        self.factor = factor
        self.out = output
        self.primary = factor == cfg["path_study"]["primary_iv"]
        self.inspect = lru_cache(maxsize=12000)(
            lambda *args: after_sale(self.market, *args)
        )

    def evaluate(self, case):
        if case.family == "Baseline":
            rows, audit = check_baseline(
                self.market, case, self.events, self.v["reference_legs"], self.primary
            )
        else:
            rows, audit = simulate(self.market, case, self.events)
        cutoff = self.v["as_of"]
        for p in rows:
            start = p["entry"].date().isoformat()
            end = p["exit"].date().isoformat() if p["exit"] is not None else cutoff
            p["earnings_dates"] = self.earnings[
                bisect_right(self.earnings, start) : bisect_right(self.earnings, end)
            ]
            p["events"] = ",".join(p["earnings_dates"])
            p["event_group"] = "跨财报" if p["events"] else "未跨财报"
            if p["exit"] is not None:
                p.update(
                    self.inspect(
                        p["entry"],
                        p["exit"],
                        p["expiry"],
                        p["strike"],
                        p["short_strike"],
                        p["debit"],
                        p["entry_mid"],
                        case.family == "Baseline",
                    )
                )
            else:
                p["observation"] = "截至末日未平仓"
        return rows, audit

    def ledger(self, case, rows):
        extras = [
            "short_strike",
            "entry_long_mid",
            "entry_short_mid",
            "entry_long_slip",
            "entry_short_slip",
            "exit_long_mid",
            "exit_short_mid",
            "exit_long_slip",
            "exit_short_slip",
            "stop_price",
            "exit_session",
            "asof_pnl",
            "iv_factor",
            "unit_size",
        ]
        name = (
            case.key
            + ("" if self.primary else "_iv" + str(self.factor).replace(".", "p"))
            + ".csv"
        )
        records = [
            {**r, "iv_factor": self.factor, "unit_size": self.v["contract_shares"]}
            for r in rows
        ]
        write_csv(self.out / name, records, TIMED_LEG_FIELDS + extras)
        return name


def measures(case, rows, cfg):
    v = cfg["backtest"]["variants"]
    period = cfg["backtest"]["study"]
    result = {}
    for label, sample in (
        ("all", rows),
        (
            "training",
            [
                p
                for p in rows
                if pd.Timestamp(period["train_start"])
                <= p["signal"]
                <= pd.Timestamp(period["train_end"])
            ],
        ),
        (
            "validation",
            [p for p in rows if p["signal"] >= pd.Timestamp(period["test_start"])],
        ),
    ):
        if label == "training" and any(
            p["exit"] is None or p["exit"] > pd.Timestamp(period["train_end"])
            for p in sample
        ):
            raise ValueError("Training sample would use outcomes after training")
        result[label] = dict(
            parameter=case.key, **asdict(case), period=label, **score(sample, v)
        )
    return result


def earnings_groups(case, rows, v, factor):
    crossed = {p["signal"] for p in rows if p["events"]}
    results = []
    for scope in ("信号组合", "逐合约或价差组"):
        for yes in (True, False):
            sample = [
                p
                for p in rows
                if (
                    (p["signal"] in crossed)
                    if scope == "信号组合"
                    else bool(p["events"])
                )
                == yes
            ]
            if scope == "逐合约或价差组":
                summary = score(sample, v)
                closed = [p for p in sample if p["exit"] is not None]
                wins = [p["pnl_usd"] for p in closed if p["pnl_usd"] > 0]
                losses = [p["pnl_usd"] for p in closed if p["pnl_usd"] < 0]
                win = len(wins) / len(closed) if closed else np.nan
                pf = (
                    sum(wins) / -sum(losses) if losses else (np.inf if wins else np.nan)
                )
            else:
                summary = score(sample, v)
                win, pf = summary["win"], summary["pf"]
            result = {
                k: summary[k]
                for k in (
                    "entries",
                    "units",
                    "open_units",
                    "capital",
                    "net",
                    "roi",
                    "realized",
                    "unrealized",
                )
            }
            results.append(
                dict(
                    parameter=case.key,
                    iv=factor,
                    scope=scope,
                    earnings=yes,
                    **result,
                    win=win,
                    pf=pf,
                )
            )
    return results


def select_cases(cases, scored, v):
    nearby = neighbor_map(cases)
    for c in cases:
        row = scored[c.key]["all"]
        peers = [scored[k]["training"]["ex_top_roi"] for k in [c.key, *nearby[c.key]]]
        row.update(
            neighbors=len(peers) - 1,
            train_neighbor_q=float(np.quantile(peers, v["neighborhood_quantile"])),
            train_neighbor_median=float(np.median(peers)),
        )

    def ordered(items):
        def metric(c):
            a = scored[c.key]["all"]
            train = scored[c.key]["training"]
            return (
                -a["train_neighbor_q"],
                -a["train_neighbor_median"],
                -train["ex_top_roi"],
                -train["median_roi"],
                c.cooldown not in (0, v["default_entry_cooldown_days"]),
                c.key,
            )

        return sorted(items, key=metric)

    named = {}
    for label in ["Baseline", "A", "B", "C", "D", "A1", "A2", "C1", "C2"]:
        family = label[:1] if label in ("A1", "A2", "C1", "C2") else label
        local = [c for c in cases if c.family == family]
        if label in ("A1", "A2", "C1", "C2"):
            gate = {
                "A1": "stop",
                "A2": "stop_sma20",
                "C1": "none",
                "C2": "after_first_profit",
            }[label]
            local = [c for c in local if c.add == gate]
        named[label] = ordered(local)[0]
    best = {}
    for family in ("Baseline", "A", "B", "C", "D"):
        available = sorted(
            (c for c in cases if c.family == family), key=lambda c: c.key
        )
        for group, metric in (
            ("训练收益率最高", "training"),
            ("全期净利最高（事后）", "all"),
        ):
            field = "roi" if metric == "training" else "net"
            best[(family, group)] = max(
                available, key=lambda c: scored[c.key][metric][field]
            )
    return nearby, named, best


def main_run(cfg, output=None):
    v = cfg["backtest"]["variants"]
    frame, events, earnings = read_inputs(cfg)
    out = Path(output or v["output"])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "earnings_calendar.csv", earnings)
    main_iv = cfg["path_study"]["primary_iv"]
    ev = Evaluation(frame, events, earnings, cfg, main_iv, out)
    incumbent_mult = 1 + ev.market.cfg["otm_fraction"]
    cases = [
        Variant("Baseline", strike_mult=incumbent_mult),
        *parameter_grid(v, incumbent_mult),
    ]
    strict = Variant("Strict", strike_mult=incumbent_mult)
    if len({c.key for c in cases}) != len(cases):
        raise ValueError("Non-unique parameter identifier")
    all_scores = {}
    campaign_rows = []
    decision_rows = []
    event_rows = []
    cached = {}
    for c in [*cases, strict]:
        rows, audit = ev.evaluate(c)
        all_scores[c.key] = measures(c, rows, cfg)
        ev.ledger(c, rows)
        event_rows.extend(earnings_groups(c, rows, v, main_iv))
        for g in signal_totals(rows, v["contract_shares"]):
            campaign_rows.append(dict(parameter=c.key, **g))
        decision_rows.extend(dict(parameter=c.key, **r) for r in audit)
        cached[c.key] = rows
    neighbors, champs, best = select_cases(cases, all_scores, v)
    names = [
        {"label": f, "selection": "训练邻域稳健", "parameter": c.key}
        for f, c in champs.items()
    ]
    names.extend(
        {"label": f, "selection": k, "parameter": c.key} for (f, k), c in best.items()
    )
    selected = {c.key: c for c in [*champs.values(), *best.values()]}
    priors = {c.key: c for c in cases}
    neigh = []
    for k in selected:
        for n in [k, *neighbors[k]]:
            neighbor = priors[n]
            changed = (
                "自身"
                if n == k
                else ",".join(
                    a for a, b in asdict(neighbor).items() if getattr(priors[k], a) != b
                )
            )
            neigh.append(
                {
                    "anchor": k,
                    "changed": changed,
                    "neighbor": n,
                    "train_trim_roi": all_scores[n]["training"]["ex_top_roi"],
                    "train_roi": all_scores[n]["training"]["roi"],
                    "validation_roi": all_scores[n]["validation"]["roi"],
                    "all_roi": all_scores[n]["all"]["roi"],
                    "net": all_scores[n]["all"]["net"],
                    "ex_top_roi": all_scores[n]["all"]["ex_top_roi"],
                }
            )
    sensitivity = []
    curves = []
    for iv in v["iv_factors"]:
        study = (
            ev if iv == main_iv else Evaluation(frame, events, earnings, cfg, iv, out)
        )
        for c in selected.values():
            rows = cached[c.key] if iv == main_iv else study.evaluate(c)[0]
            if iv != main_iv:
                study.ledger(c, rows)
                event_rows.extend(earnings_groups(c, rows, v, iv))
            metrics = all_scores[c.key] if iv == main_iv else measures(c, rows, cfg)
            sensitivity.extend(dict(iv=iv, **q) for q in metrics.values())
            if iv == main_iv:
                daily = defaultdict(float)
                realized = defaultdict(float)
                for p in rows:
                    for day, change in p["equity_changes"].items():
                        daily[day] += change
                    if p["exit"] is not None:
                        realized[p["exit"]] += p["pnl_usd"]
                mark = cash = 0.0
                for day in sorted(daily):
                    mark += daily[day]
                    cash += realized[day]
                    curves.append(
                        {
                            "parameter": c.key,
                            "date": day,
                            "realized_pnl": cash,
                            "marked_pnl": mark,
                        }
                    )
    full = pd.DataFrame([group["all"] for group in all_scores.values()])
    write_csv(out / "grid.csv", full)
    write_csv(
        out / "comparison.csv",
        [
            dict(selection=k, **all_scores[champs[k].key]["all"])
            for k in ("Baseline", "A", "B", "C", "D")
        ],
    )
    for fam in ("A", "B", "C", "D"):
        write_csv(out / (fam + "_summary.csv"), full[full.family == fam])
    write_csv(
        out / "grid_by_period.csv", [s for p in all_scores.values() for s in p.values()]
    )
    for filename, rows in [
        ("selection.csv", names),
        ("neighbors.csv", neigh),
        ("campaigns.csv", campaign_rows),
        ("decisions.csv", decision_rows),
        ("earnings_groups.csv", event_rows),
        ("sensitivity.csv", sensitivity),
        ("equity.csv", curves),
    ]:
        write_csv(out / filename, rows)
    from .variant_report import report

    report(out, cfg, events, cases, champs, all_scores, neighbors, strict)
    print(
        f"{len(events)} signals; {len(cases) - 1} variant settings; results in {out}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Explicitly run the offline parameter study"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.run or cfg["backtest"]["variants"]["enabled"]:
        main_run(cfg, args.output)
    else:
        print("变体回测默认关闭。独立运行请指定 --run。")


if __name__ == "__main__":
    main()
