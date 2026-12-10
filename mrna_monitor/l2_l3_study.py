"""Offline MRNA L2/L3 ablations. The default monitor and both pricing models stay frozen."""

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import load_config
from .l3_rules import RuleSwitches, switches
from .rule_execution import (
    campaign_data,
    collect_candidates,
    paper_checks,
    single_calls,
)
from .rule_metrics import EntryMetrics, option_metrics
from .rule_report import write_report
from .rule_trace import END, OOS, OUTPUT, START, audit_baseline
from .variant_calls import Market
from .variant_study import read_inputs, write_csv


def condition_stream(frame, trace, opts, c4_series):
    # L2 T dates and invalidations are invariant. L3 can raise 2 to 3 but cannot change
    # the truth of level>=2. V1 has its own clock. Reconcile the winner via process_close.
    from .l3_rules import depth_required, eligibility

    state = {}
    used = {}
    events = []
    gap = frame.attrs["cluster_gap"]
    last = -gap - 1
    for i, (row, t) in enumerate(zip(frame.itertuples(), trace.itertuples())):
        qualified = (
            eligibility(frame, i, state, bool(t.l2_codes), opts.eligibility_sessions)
            if opts.eligibility_sessions
            else t.g1_level
        )
        if not (
            qualified
            and t.g3_sma200
            and row.distance60 >= depth_required(row, frame.attrs["base_depth"], opts)
        ):
            continue
        codes = t.raw_c.split("+") if t.raw_c else []
        if opts.strong_pullback and c4_series[i]:
            codes.append("C4")
        fresh = [c for c in codes if used.get(c) != t.swing_id]
        if not fresh:
            continue
        day = frame.index[i]
        if i - last > gap:
            cluster = day
        last = i
        used.update({c: t.swing_id for c in fresh})
        events.append({"date": day, "cluster": cluster, "signals": fresh})
    return events


class Experiment:
    def __init__(self, cfg, frame, trace, archived):
        from .l3_rules import strong_pullback

        self.cfg = cfg
        self.frame = frame.loc[START:END].copy()
        self.frame.attrs.update(
            cluster_gap=cfg["backtest"]["study"]["cluster_gap"],
            base_depth=cfg["thresholds"]["confirmation"]["min_high60_drawdown"],
        )
        self.metrics = EntryMetrics(frame)
        self.market = Market(frame, cfg, cfg["path_study"]["primary_iv"])
        self.trace = trace
        self.c4 = [
            strong_pullback(frame, i) for i in frame.index.get_indexer(self.frame.index)
        ]
        # Supply pre-start history for the 10- and 3-session C4 windows, also to the live replay.
        self.archived = archived
        self.signals = {}
        self.executions = {}
        self.results = {}
        self.parameters = {}
        aug = frame.loc["2026-08"]
        gap = aug.Open / frame.Close.shift(1).reindex(aug.index) - 1
        self.shock = gap.idxmax()
        self.shock_gap = gap.max()
        self.anchor_dates = set()

    def evaluate(self, label, opts):
        skey = (
            opts.eligibility_sessions,
            opts.adaptive_floor,
            opts.atr_multiple,
            opts.strong_pullback,
        )
        if skey not in self.signals:
            self.signals[skey] = condition_stream(self.frame, self.trace, opts, self.c4)
        events = self.signals[skey]
        key = (
            tuple((e["date"], tuple(e["signals"])) for e in events),
            opts.confirmation_entry,
            opts.cluster_add,
        )
        if key not in self.executions:
            decisions, legs = single_calls(self.market, events, opts)
            campaigns = campaign_data(legs)
            paper = paper_checks(self.frame, events, self.cfg, opts)
            records = []
            for e in events:
                d = e["date"]
                k = self.market.frame.index.get_loc(d)
                f = self.market.frame
                rec = {
                    "signal": d,
                    "codes": "+".join(e["signals"]),
                    "cluster": e["cluster"],
                    "close": f.Close.iat[k],
                    "signal_ret20": f.Close.iat[k + 20] / f.Close.iat[k] - 1
                    if k + 20 < len(f)
                    else np.nan,
                    **decisions[d],
                    **paper[d],
                    **campaigns.get(d, {}),
                }
                if "entry" in rec:
                    rec.update(
                        {
                            f"entry_{name}": val
                            for name, val in self.metrics.metrics.loc[
                                rec["entry"]
                            ].items()
                        }
                    )
                records.append(rec)
            signals = pd.DataFrame(records).set_index("signal")
            for field in (
                "entry",
                "paper_entry",
                "option_pnl",
                "option_cost",
                "option_roi",
                "contracts",
                "settled",
            ):
                if field not in signals:
                    signals[field] = pd.NaT if field.endswith("entry") else np.nan
            clusters = {
                p["cluster"]
                for p in legs
                if p["entry"] < self.shock
                and (p["exit"] is None or p["exit"] >= self.shock)
            }
            if label == "Baseline":
                self.anchor_dates = set(signals.index[signals.cluster.isin(clusters)])
                self.verify_baseline(events, legs, signals)
            clusters.update(
                signals.loc[signals.index.isin(self.anchor_dates), "cluster"]
            )
            signals["gap_cluster"] = signals.cluster.isin(clusters)
            collected = []
            for scope in ("full", "train", "oos"):
                mask = (
                    signals.index < OOS
                    if scope == "train"
                    else signals.index >= OOS
                    if scope == "oos"
                    else np.ones(len(signals), dtype=bool)
                )
                for drop in (False, True):
                    sample = signals[mask & (~signals.gap_cluster if drop else True)]
                    entered = sample[sample.entry.notna()]
                    stats = {
                        "scope": scope,
                        "exclude_gap_cluster": drop,
                        "candidates": len(sample),
                        "clusters": sample.cluster.nunique(),
                        "paper_records": sample.paper_entry.notna().sum(),
                        "removed_cluster_ids": "+".join(
                            sorted(d.date().isoformat() for d in clusters)
                        ),
                        **option_metrics(entered, legs),
                        **self.metrics.summarize(entered.entry, scope),
                    }
                    collected.append(stats)
            self.executions[key] = (signals, pd.DataFrame(collected))
        self.results[label] = self.executions[key]
        self.parameters[label] = opts
        return self.results[label]

    def verify_baseline(self, events, legs, signals):
        if [(e["date"], e["cluster"], e["signals"]) for e in events] != [
            (e["signal"], e["cluster"], e["codes"].split(",")) for e in self.archived
        ]:
            raise ValueError(
                "Baseline candidates/codes/clusters diverge from frozen archive"
            )
        arc = pd.read_csv(
            self.cfg["backtest"]["variants"]["reference_legs"],
            parse_dates=["signal", "entry", "exit", "expiry"],
        )
        now = pd.DataFrame(legs).set_index(["signal", "leg"]).sort_index()
        arc = arc.set_index(["signal", "leg"]).sort_index()
        pd.testing.assert_index_equal(now.index, arc.index)
        for col in ("entry", "exit", "expiry", "reason"):
            pd.testing.assert_series_equal(now[col], arc[col], check_dtype=False)
        for col in ("strike", "debit", "entry_slip", "exit_slip", "pnl_usd"):
            np.testing.assert_allclose(now[col], arc[col], rtol=1e-8, atol=1e-7)
        expected = self.trace.index[self.trace.paper_recorded]
        if not signals.index[signals.paper_entry.notna()].equals(expected):
            raise ValueError("Baseline paper records diverge from daily audit")

    def scores(self, label):
        stats = self.results[label][1]
        result = stats[~stats.exclude_gap_cluster].set_index("scope").timing_score
        return result.to_dict()

    def pick(self, labels):
        # Only mature training forward outcomes participate. A tie goes to the simpler settings.
        def order(label):
            o = self.parameters[label]
            switches_on = sum(
                map(
                    bool,
                    (
                        o.eligibility_sessions,
                        o.adaptive_floor,
                        o.strong_pullback,
                        o.confirmation_entry != "off",
                        o.cluster_add,
                        o.label_l2_strength,
                    ),
                )
            )
            return (-self.scores(label)["train"], switches_on, labels.index(label))

        return min(labels, key=order)


def run_grid(study):
    baseline = RuleSwitches()
    e = study.evaluate
    e("Baseline", baseline)
    for n in (40, 60):
        e(f"V1-N{n}", replace(baseline, eligibility_sessions=n))
    for f, k in product((0.08, 0.10), (2.5, 3.0)):
        e(f"V3-{f:.0%}-{k:g}", replace(baseline, adaptive_floor=f, atr_multiple=k))
    e("V4", replace(baseline, strong_pullback=True))
    for mode in ("a", "b"):
        e("V5" + mode, replace(baseline, confirmation_entry=mode))
    e("V6", replace(baseline, cluster_add=True))
    e("V7", replace(baseline, label_l2_strength=True))
    for n in (40, 60):
        o = replace(baseline, eligibility_sessions=n)
        e(f"C1-N{n}", o)
        for f, k in product((0.08, 0.10), (2.5, 3.0)):
            o3 = replace(o, adaptive_floor=f, atr_multiple=k)
            e(f"C2-N{n}-{f:.0%}-{k:g}", o3)
            e(f"C3-N{n}-{f:.0%}-{k:g}", replace(o3, strong_pullback=True))
    signal_labels = [k for k in study.results if k not in ("V5a", "V5b", "V6", "V7")]
    parent = study.pick(signal_labels)
    for mode in ("a", "b"):
        e("C4-V5" + mode, replace(study.parameters[parent], confirmation_entry=mode))
    delayed = study.pick(["C4-V5a", "C4-V5b"])
    e(delayed + "-V6", replace(study.parameters[delayed], cluster_add=True))
    winner = study.pick([parent, delayed, delayed + "-V6"])
    return parent, delayed, winner


def combined_tables(study):
    base = study.results["Baseline"][0]
    rows = []
    metrics = []
    for name, (signals, stats) in study.results.items():
        fields = asdict(study.parameters[name])
        metrics.extend(
            dict(variant=name, **fields, **r) for r in stats.to_dict("records")
        )
        for d in base.index.union(signals.index):
            new = signals.loc[d].to_dict() if d in signals.index else {}
            old = base.loc[d].to_dict() if d in base.index else {}

            def change(a, b):
                if pd.isna(a):
                    return "新增" if pd.notna(b) else "均无"
                if pd.isna(b):
                    return "消失"
                return "相同" if a == b else "移期"

            rows.append(
                {
                    "variant": name,
                    "signal": d,
                    "split": "train" if d < OOS else "oos",
                    "candidate_change": (
                        "新增"
                        if not old
                        else "消失"
                        if not new
                        else "代码变化"
                        if new["codes"] != old["codes"]
                        else "相同"
                    ),
                    "entry_change": change(old.get("entry"), new.get("entry")),
                    "paper_change": change(
                        old.get("paper_entry"), new.get("paper_entry")
                    ),
                    "signal_close": new.get("close", old.get("close")),
                    "forward20_from_signal": new.get(
                        "signal_ret20", old.get("signal_ret20")
                    ),
                    "baseline_codes": old.get("codes"),
                    "baseline_entry": old.get("entry"),
                    "baseline_entry_spot": old.get("entry_spot"),
                    "baseline_entry_r20": old.get("entry_r20"),
                    "baseline_paper_entry": old.get("paper_entry"),
                    **new,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    warm, archived, _ = read_inputs(cfg)
    if warm.index[-1] != END or cfg["symbol"] != "MRNA":
        raise ValueError("Expected frozen MRNA bars")
    frame = warm.loc[START:END]
    trace, l2, _ = audit_baseline(frame, cfg)
    study = Experiment(cfg, warm, trace, archived)
    selection = run_grid(study)
    requested = switches(cfg)
    if requested:
        study.evaluate("配置回放", requested)
    winner = study.parameters[selection[-1]]
    direct = collect_candidates(warm, cfg, winner, start=START)
    if [(e["date"], "+".join(e["signals"])) for e in direct] != list(
        study.results[selection[-1]][0].codes.items()
    ):
        raise ValueError("Selected signal stream differs from production process_close")
    signals, summary = combined_tables(study)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, table in [
        ("blocker_attribution", trace.reset_index()),
        ("l2_events", l2),
        ("variant_signals", signals),
        ("variant_summary", summary),
    ]:
        write_csv(OUTPUT / (filename + ".csv"), table)
    overlay = {"extends": "config.yaml", "l2_l3_variants": winner.overlay()}
    Path("config.proposed.yaml").write_text(
        yaml.safe_dump(overlay, sort_keys=False, allow_unicode=True), encoding="utf8"
    )
    write_report(OUTPUT, study, trace, l2, signals, summary, selection)


if __name__ == "__main__":
    main()
