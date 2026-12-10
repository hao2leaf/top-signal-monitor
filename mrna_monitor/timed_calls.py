"""L3 calls with a scheduled add and a trading-session lockout across all clusters."""

import pandas as pd

from .call_addon import OPEN_ONLY
from .cluster_calls import OpenCallOrders


def rotate_base(base, day, following):
    if base is None:
        return "首个信号"
    if base["exit"] is not None:
        return "前首仓已平"
    if following == base["scheduled_sell"] or following == base["expiry"]:
        return "前首仓原定同一开盘卖出"
    base.update(
        sell_signal=day,
        scheduled_sell=following,
        reason="新信号换仓",
        status="待开盘卖出",
    )
    return "先平前首仓"


def replay_timed_calls(market, events, settings):
    delay = settings["add_after_calendar_days"]
    cooldown = settings["ignore_sessions_after_add"]
    if type(delay) is not int or delay < 1 or type(cooldown) is not int or cooldown < 0:
        raise ValueError("Invalid add or cooldown interval")
    by_day = {pd.Timestamp(e["date"]): e for e in events}
    if len(by_day) != len(events):
        raise ValueError("Duplicate L3 signal date")
    if not by_day:
        return [], []
    if (market.frame.index.get_indexer(list(by_day)) < 0).any():
        raise ValueError("L3 signal outside the observed sessions")

    orders = OpenCallOrders(market)
    days = market.days
    decisions = []
    last_signal = max(by_day)
    base = None
    for i in range(days.get_loc(min(by_day)), len(market.frame)):
        day, following = days[i : i + 2]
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
        if day in by_day:
            event = by_day[day]
            audit = {
                "signal": day,
                "cluster": event["cluster"],
                "codes": ",".join(event["signals"]),
                "prior_signal": base["signal"] if base is not None else None,
                "prior_add": base["planned_add"] if base is not None else None,
                "prior_first_eligible": base["first_eligible"]
                if base is not None
                else None,
                "open_add_signals": ", ".join(
                    str(p["signal"].date())
                    for p in orders.positions
                    if p["leg"] == "补仓"
                    and p["entry"] is not None
                    and p["exit"] is None
                ),
            }
            decisions.append(audit)
            if base is not None and day < base["first_eligible"]:
                if day < base["planned_add"]:
                    why = "前首仓尚未到补仓日"
                elif day == base["planned_add"]:
                    why = "补仓当日"
                else:
                    elapsed = i - days.get_loc(base["planned_add"])
                    why = f"补仓后第{elapsed}个交易日"
                audit.update(accepted=False, action=why)
                continue

            expiry, add_expiry = market.expiries(i, OPEN_ONLY)
            add_i = days.searchsorted(following + pd.Timedelta(days=delay))
            first_allowed = add_i + cooldown + 1
            if first_allowed >= len(days) or days[add_i] >= add_expiry:
                raise ValueError(
                    "Timed call schedule outside the calendar or contract life"
                )
            action = rotate_base(base, day, following)
            base = orders.order(event, "信号仓", i, expiry)
            base.update(
                planned_add=days[add_i],
                add_expiry=add_expiry,
                first_eligible=days[first_allowed],
            )
            audit.update(
                accepted=True,
                action=action,
                scheduled_entry=following,
                planned_add=base["planned_add"],
                first_eligible=base["first_eligible"],
            )
        if day >= last_signal and all(p["exit"] is not None for p in orders.positions):
            break
    return orders.positions, decisions
