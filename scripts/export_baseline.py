"""Export or verify the frozen MRNA Baseline handoff from its existing research ledgers."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from math import fsum
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = "2026-12-09"
OOS_START = "2023-01-01"
JUMP_SIGNAL = "2026-08-07"
OUTPUT = Path("reports/baseline") / f"{CUTOFF}.json"
FILES = {
    "prices": "reports/l2_diagnostics/prices.csv.gz",
    "spread_model": "reports/trained_paths.json",
    "candidates": "reports/l2_combined/l3_calls/l3_timed_signals.csv",
    "contracts": "reports/l2_combined/l3_calls/l3_timed_legs.csv",
    "daily_gates": "reports/l2_l3_variants/blocker_attribution.csv",
    "scope_metrics": "reports/l2_l3_variants/variant_summary.csv",
}


def rows(root, source):
    with (root / FILES[source]).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    data = path.read_bytes()
    if path.suffix != ".gz":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def make_leg(row):
    return {
        "entry": row["entry"],
        "exit": row["exit"],
        "expiry": row["expiry"],
        "strike": float(row["strike"]),
        "capital_usd": float(row["debit"]) * 100,
        "net_pnl_usd": float(row["pnl_usd"]),
        "roi": float(row["roi"]),
        "exit_reason": row["reason"],
    }


def summarize(signals):
    trades = [s for s in signals if s["call_entered"]]
    legs = [leg for t in trades for leg in (t["base"], t["addon"]) if leg]
    cost = fsum(p["capital_usd"] for p in legs)
    pnl = fsum(p["net_pnl_usd"] for p in legs)
    wins = sum(t["net_pnl_usd"] > 0 for t in trades)
    return {
        "candidates": len(signals),
        "candidate_clusters": len({s["cluster"] for s in signals}),
        "paper_spread_records": sum(s["paper_spread_recorded"] for s in signals),
        "call_entries": len(trades),
        "addons": sum(t["addon"] is not None for t in trades),
        "contracts": len(legs),
        "winning_signals": wins,
        "win_rate": wins / len(trades) if trades else None,
        "capital_usd": round(cost, 8),
        "net_pnl_usd": round(pnl, 8),
        "roi": pnl / cost if cost else None,
    }


def build(root):
    days = rows(root, "daily_gates")
    if days[-1]["date"] != CUTOFF:
        raise ValueError("Daily gate history does not cover the frozen cutoff")
    gates = {d["date"]: d for d in days if d["candidate"] == "True"}
    candidates = rows(root, "candidates")
    if [c["signal"] for c in candidates] != list(gates):
        raise ValueError("Candidate dates disagree with the daily signal ledger")
    legs = defaultdict(dict)
    for row in rows(root, "contracts"):
        date, role = row["signal"], row["leg"]
        if date not in gates or role in legs[date] or role not in ("信号仓", "补仓"):
            raise ValueError(f"Unmatched or duplicate contract: {date}, {role}")
        if not row["exit"] or not (date < row["entry"] <= row["exit"] <= CUTOFF):
            raise ValueError(f"Expected a settled, opening-only contract: {date}")
        legs[date][role] = make_leg(row)

    signals = []
    for c in candidates:
        date = c["signal"]
        g = gates[date]
        codes = c["codes"].split(",")
        if codes != g["candidate_codes"].split("+"):
            raise ValueError(f"Confirmation codes differ on {date}")
        book = legs[date]
        entered = c["accepted"] == "True"
        if set(book) != ({"信号仓", "补仓"} if entered else set()):
            raise ValueError(f"Decision and actual legs differ on {date}")
        cost = fsum(p["capital_usd"] for p in book.values())
        pnl = fsum(p["net_pnl_usd"] for p in book.values())
        signals.append(
            {
                "date": date,
                "cluster": c["cluster"],
                "codes": codes,
                "close": float(g["close"]),
                "call_entered": entered,
                "call_decision": c["action"],
                "paper_spread_recorded": g["paper_recorded"] == "True",
                "paper_gate": g["first_blocker"],
                "base": book.get("信号仓"),
                "addon": book.get("补仓"),
                "capital_usd": round(cost, 8),
                "net_pnl_usd": round(pnl, 8),
                "roi": pnl / cost if cost else None,
            }
        )

    gap_cluster = next(s["cluster"] for s in signals if s["date"] == JUMP_SIGNAL)
    scopes = {
        "full": signals,
        "train": [s for s in signals if s["date"] < OOS_START],
        "oos": [s for s in signals if s["date"] >= OOS_START],
        "full_ex_aug07": [s for s in signals if s["date"] != JUMP_SIGNAL],
        "full_ex_gap_cluster": [s for s in signals if s["cluster"] != gap_cluster],
        "oos_ex_aug07": [
            s for s in signals if s["date"] >= OOS_START and s["date"] != JUMP_SIGNAL
        ],
        "oos_ex_gap_cluster": [
            s for s in signals if s["date"] >= OOS_START and s["cluster"] != gap_cluster
        ],
    }
    summary = {k: summarize(v) for k, v in scopes.items()}
    # Check independently reported counts and net amounts before distributing the derived copy.
    for r in rows(root, "scope_metrics"):
        if r["variant"] != "Baseline":
            continue
        key = r["scope"]
        if r["exclude_gap_cluster"] == "True" and key != "train":
            key += "_ex_gap_cluster"
        m = summary[key]
        if (
            m["candidates"] != int(r["candidates"])
            or m["call_entries"] != int(r["entries"])
            or abs(m["net_pnl_usd"] - float(r["net_pnl"])) >= 0.01
            or abs(m["capital_usd"] - float(r["capital"])) >= 0.01
        ):
            raise ValueError(f"Baseline scope metrics disagree: {key}")
    return {
        "schema_version": 1,
        "symbol": "MRNA",
        "as_of": CUTOFF,
        "first_session": days[0]["date"],
        "last_session": days[-1]["date"],
        "oos_start": OOS_START,
        "currency": "USD",
        "shares_per_contract": 100,
        "gap_date": "2026-08-19",
        "gap_cluster": gap_cluster,
        "source_files": {
            k: {"path": v, "sha256": digest(root / v)} for k, v in FILES.items()
        },
        "daily_diagnostics": {
            "sessions": len(days),
            "l2_dates": sum(bool(d["l2_codes"]) for d in days),
            "investigated_days": sum(d["universe"] == "True" for d in days),
            "level_first": sum(
                d["universe"] == "True" and d["first_blocker"] == "内部级别不足"
                for d in days
            ),
            "level_only": sum(
                d["universe"] == "True" and d["sole_blocker"] == "内部级别不足"
                for d in days
            ),
        },
        "summary": summary,
        "signals": signals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Refresh the dated JSON in reports/baseline",
    )
    args = parser.parse_args()
    snapshot = build(ROOT)
    path = ROOT / OUTPUT
    if args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        contents = (
            json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        temp = None
        try:
            with NamedTemporaryFile(
                "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
            ) as stream:
                temp = Path(stream.name)
                stream.write(contents)
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    elif not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != snapshot:
        parser.exit(1, f"Snapshot differs from the source ledgers: {OUTPUT}\n")
    stats = snapshot["summary"]["full"]
    print(
        f"{CUTOFF} | {stats['candidates']} candidates | {stats['call_entries']} entries | net USD {stats['net_pnl_usd']:,.2f}"
    )


if __name__ == "__main__":
    main()
