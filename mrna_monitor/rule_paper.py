"""Optional close confirmation and next-open paper fills, using the incumbent spread model."""

import json
from pathlib import Path

import pandas as pd

from .l3_rules import cluster_gate, confirmation_action
from .path_options import Rule, UnavailableContract, open_contract


def admission(ledger, cluster, date, source, allow_add):
    if any(
        b["date"] == date or b.get("source_signal_date", b["date"]) == source["date"]
        for b in ledger
    ):
        return "same_day_record"
    group = [b for b in ledger if b["cluster"] == cluster]
    gate = cluster_gate(
        len(group),
        any(b["status"] == "open" for b in group),
        group[0]["spot"] if allow_add and group else 0,
        source["close"],
        source["atr"],
        allow_add,
    )
    if gate == "additional" and group[0]["date"] > source["date"]:
        return "cluster_open"
    return gate


def make_book(day, spot, low, rv, cfg, cluster, codes):
    path = cfg["path_study"]
    model = json.loads(Path(path["model_file"]).read_text(encoding="utf8"))
    branch = "L3_slope_on" if path["require_positive_slope"] else "L3_slope_off"
    selected = model["rules"].get(branch)
    if not selected:
        raise RuntimeError(f"No mature training sample/model for {branch}")
    book = open_contract(
        day,
        spot,
        low,
        rv,
        Rule(**selected),
        model["iv"],
        model["pricing"],
        model["rate"],
    )
    return dict(
        book,
        cluster=cluster,
        signals=codes,
        marks=[],
        branch=branch,
        train_end=model["train_end"],
    )


def fill_confirmed_open(state, frame, cfg, opts):
    if not state.get("l3_next_open"):
        return
    ticket = state["l3_next_open"]
    day = frame.index[-1].date().isoformat()
    if day <= ticket["confirmation"]:
        return
    if len(frame) < 2 or frame.index[-2].date().isoformat() != ticket["confirmation"]:
        raise ValueError("Missing scheduled L3 opening session")
    state.pop("l3_next_open")
    ledger = state.setdefault("paper_l3", [])
    reason = admission(ledger, ticket["cluster"], day, ticket, opts.cluster_add)
    if reason in ("available", "additional"):
        try:
            book = make_book(
                day,
                frame.Open.iat[-1],
                ticket["low"],
                frame.rv20.iat[-2],
                cfg,
                ticket["cluster"],
                ticket["codes"],
            )
        except UnavailableContract:
            reason = "specified_spread_unavailable"
        else:
            # Opening exposure is marked at its first close (age zero).
            book.update(
                source_signal_date=ticket["date"],
                entry_session="open",
                checked_through=ticket["confirmation"],
                last_date=ticket["confirmation"],
                age=-1,
            )
            ledger.append(book)
            reason = "filled"
    state.setdefault("l3_entry_log", []).append(
        {"source": ticket["date"], "day": day, "status": reason}
    )


def decide_pending(state, frame, codes, cfg, opts):
    from .paper import cluster_for_signal

    today = frame.index[-1].date().isoformat()
    pending = state.setdefault("l3_waiting", [])
    if codes and not any(p["date"] == today for p in pending):
        pending.append(
            {
                "date": today,
                "codes": list(codes),
                "low": float(frame.Low.iat[-1]),
                "close": float(frame.Close.iat[-1]),
                "atr": float(frame.atr14.iat[-1]),
                "cluster": cluster_for_signal(
                    state, frame, cfg["backtest"]["study"]["cluster_gap"]
                ),
            }
        )
    kept = []
    chosen = None
    for ticket in pending:
        idx = frame.index.get_indexer([pd.Timestamp(ticket["date"])])[0]
        if idx < 0:
            raise ValueError("Missing pending L3 candidate bar")
        action = confirmation_action(
            frame, len(frame) - 1, idx, opts.confirmation_entry
        )
        if action == "pending":
            kept.append(ticket)
            continue
        if action in ("confirmed", "fallback"):
            gate = admission(
                state.get("paper_l3", []),
                ticket["cluster"],
                today,
                ticket,
                opts.cluster_add,
            )
            if chosen is not None:
                action = "same_day_record"
            elif gate not in ("available", "additional"):
                action = gate
            else:
                chosen = {**ticket, "confirmation": today}
                state["l3_next_open"] = chosen
        state.setdefault("l3_entry_log", []).append(
            {"source": ticket["date"], "day": today, "status": action}
        )
    state["l3_waiting"] = kept
    return chosen
