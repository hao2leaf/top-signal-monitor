"""Execute rule candidates using unchanged single-call pricing and next-open exits."""

from collections import defaultdict
from math import fsum

import pandas as pd

from .call_addon import OPEN_ONLY
from .cluster_calls import OpenCallOrders
from .l3_rules import cluster_gate, confirmation_action
from .paper import mark_positions, prepare_entry
from .rule_paper import decide_pending, fill_confirmed_open
from .state import empty_state, process_close
from .timed_calls import rotate_base


def collect_candidates(frame, cfg, opts, *, start=None):
    local = {
        **cfg,
        "path_study": {**cfg["path_study"], "historical": True},
        "l2_l3_variants": opts.overlay(),
    }
    state = empty_state()
    events = []
    gap = cfg["backtest"]["study"]["cluster_gap"]
    previous = -gap - 1
    begin = frame.index.searchsorted(start) if start is not None else 0
    for i in range(begin, len(frame)):
        for e in process_close(frame, i, state, local):
            if e["type"] != "level3":
                continue
            day = frame.index[i]
            if i - previous > gap:
                cluster = day
            events.append({"date": day, "cluster": cluster, "signals": e["signals"]})
            previous = i
    return events


def paper_checks(frame, events, cfg, opts):
    state = empty_state()
    by_day = {e["date"]: e["signals"] for e in events}
    local = {**cfg, "l2_l3_variants": opts.overlay()}
    result = {d: {"paper_status": "pending"} for d in by_day}
    for i, day in enumerate(frame.index):
        if (
            day not in by_day
            and not state.get("l3_next_open")
            and not state.get("l3_waiting")
        ):
            continue
        asof = frame.iloc[: i + 1]
        if opts.confirmation_entry != "off":
            fill_confirmed_open(state, asof, local, opts)
        mark_positions(state, asof)
        if opts.confirmation_entry == "off":
            if prepare_entry(state, asof, by_day[day], local):
                result[day].update(paper_status="filled", paper_entry=day)
            else:
                result[day]["paper_status"] = state["paper_last_skip"]
        else:
            decide_pending(state, asof, by_day.get(day, []), local, opts)
    for item in state.get("l3_entry_log", []):
        row = result[pd.Timestamp(item["source"])]
        row["paper_status"] = item["status"]
        if item["status"] == "filled":
            row["paper_entry"] = pd.Timestamp(item["day"])
    return result


def candidate_decisions(frame, events, mode):
    """Earliest confirmation at each close. Censored waits do not become expired."""
    decisions = {}
    schedules = defaultdict(list)
    for e in events:
        source = e["date"]
        i = frame.index.get_loc(source)
        action = "immediate" if mode == "off" else "pending"
        when = i
        if mode != "off":
            for j in range(i + 1, min(i + 6, len(frame))):
                when = j
                action = confirmation_action(frame, j, i, mode)
                if action != "pending":
                    break
        day = frame.index[when]
        decisions[source] = {
            "timing_decision": action,
            "decision_date": day if action != "pending" else pd.NaT,
        }
        # Nothing is exposed to the order engine until the actual decision close.
        if action in ("immediate", "confirmed", "fallback"):
            schedules[day].append(e)
    return decisions, schedules


def single_calls(m, events, opts):
    decisions, scheduled = candidate_decisions(m.frame, events, opts.confirmation_entry)
    orders = OpenCallOrders(m)
    by_day = {e["date"]: e for e in events}
    heads = defaultdict(list)
    base = None
    delay = m.timing["add_after_calendar_days"]
    cooldown = m.timing["ignore_sessions_after_add"]
    if not events:
        return decisions, []
    for i in range(m.days.get_loc(events[0]["date"]), len(m.frame)):
        day, following = m.days[i : i + 2]
        orders.at_open(i)
        if base is not None and base["entry"] == day:
            orders.order(
                by_day[base["signal"]],
                "补仓",
                i,
                base["add_expiry"],
                scheduled_buy=base["planned_add"],
            )
        orders.mark_closes(i)
        ordered_today = False
        for e in scheduled.get(day, []):
            source, cluster = e["date"], e["cluster"]
            decision = decisions[source]
            if ordered_today:
                decision["trade_status"] = "same_open"
                continue
            origin_i = m.days.get_loc(source)
            group = heads[cluster]
            any_open = any(
                p["cluster"] == cluster and p["entry"] is not None and p["exit"] is None
                for p in orders.positions
            )
            extra = False
            if opts.cluster_add:
                gate = cluster_gate(
                    len(group),
                    any_open,
                    group[0]["entry_spot"] if group else 0,
                    m.close[origin_i],
                    m.atr[origin_i],
                    True,
                )
                if gate == "additional" and group[0]["entry"] > source:
                    gate = "cluster_open"
                if gate in ("cluster_cap", "cluster_open"):
                    decision["trade_status"] = gate
                    continue
                extra = gate == "additional"
            if not extra and base is not None and source < base["first_eligible"]:
                decision["trade_status"] = "cooldown"
                continue
            expiry, add_expiry = m.expiries(origin_i, OPEN_ONLY)
            add_i = m.days.searchsorted(following + pd.Timedelta(days=delay))
            if m.days[add_i] >= add_expiry or following >= expiry:
                decision["trade_status"] = "outside_contract_life"
                continue
            action = "同簇额外入场" if extra else rotate_base(base, day, following)
            base = orders.order(e, "信号仓", i, expiry)
            base.update(
                planned_add=m.days[add_i],
                add_expiry=add_expiry,
                first_eligible=m.days[add_i + cooldown + 1],
            )
            heads[cluster].append(base)
            decision.update(
                trade_status="ordered", scheduled_entry=following, entry_reason=action
            )
            ordered_today = True
    for p in orders.positions:
        if p["entry"] is None:
            continue
        e = decisions[p["signal"]]
        if p["leg"] == "信号仓":
            e.update(
                trade_status="filled", entry=p["entry"], entry_spot=p["entry_spot"]
            )
        last = p["exit"] if p["exit"] is not None else m.frame.index[-1]
        change = {}
        previous = 0.0
        for j in range(p["entry_i"], m.days.get_loc(last) + 1):
            d = m.days[j]
            if d == p["exit"]:
                net = p["pnl_usd"]
            else:
                mid, fee = m.single_quote(j, p["expiry"], p["strike"], False)
                net = 100 * (max(0.0, mid - fee) - p["debit"])
            change[d] = net - previous
            previous = net
        p.update(cash_paid=100 * p["debit"], asof_pnl=previous, equity_changes=change)
    return decisions, [p for p in orders.positions if p["entry"] is not None]


def campaign_data(legs):
    groups = defaultdict(list)
    for p in legs:
        groups[p["signal"]].append(p)
    result = {}
    for day, positions in groups.items():
        cost = fsum(p["cash_paid"] for p in positions)
        pnl = fsum(p["asof_pnl"] for p in positions)
        result[day] = {
            "contracts": len(positions),
            "option_cost": cost,
            "option_pnl": pnl,
            "option_roi": pnl / cost,
            "settled": all(p["exit"] is not None for p in positions),
            "first_exit": positions[0]["exit"],
            "add_entry": next(
                (p["entry"] for p in positions if p["leg"] == "补仓"), None
            ),
            "add_exit": next(
                (p["exit"] for p in positions if p["leg"] == "补仓"), None
            ),
        }
    return result
