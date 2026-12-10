"""One replacement per active round, with an independent scheduled add for each filled base."""

import pandas as pd

from .call_addon import OPEN_ONLY
from .cluster_calls import OpenCallOrders
from .timed_calls import rotate_base


class RoundOrders(OpenCallOrders):
    def buy(self, position, i):
        try:
            super().buy(position, i)
        except ValueError as exc:
            position.update(status="未成交", reason=str(exc))


def replay_rounds(market, events, settings):
    by_day = {pd.Timestamp(e["date"]): e for e in events}
    if len(by_day) != len(events) or any(d not in market.frame.index for d in by_day):
        raise ValueError("Each L3 must have a unique observed closing date")
    if not by_day:
        return [], []
    delay, cooldown = (
        settings["add_after_calendar_days"],
        settings["ignore_sessions_after_add"],
    )
    if type(delay) is not int or delay < 1 or type(cooldown) is not int or cooldown < 0:
        raise ValueError("Invalid scheduled add or cooldown")
    book, days, audit = RoundOrders(market), market.days, []
    round_id, current, last_base, rotated = 0, [], None, False
    pending = None
    for i in range(days.get_loc(min(by_day)), len(market.frame)):
        day, following = days[i : i + 2]
        book.at_open(i)
        if pending:
            base, decision = pending
            if base["entry"] == day:
                round_id = base["round"]
                if base["role"] == "轮首":
                    current = []
                rotated = base["role"] == "轮内换入"
                last_base = base
                add = book.order(
                    by_day[base["signal"]],
                    "补仓",
                    i,
                    base["add_expiry"],
                    scheduled_buy=base["planned_add"],
                )
                add.update(round=round_id, role=base["role"])
                current.extend([base, add])
                decision["filled"] = True
            else:
                decision.update(accepted=False, action="首仓未成交，未消耗换仓资格")
            pending = None
        book.mark_closes(i)
        if day not in by_day:
            continue
        live = [p for p in current if p["exit"] is None and p["status"] != "未成交"]
        event = by_day[day]
        decision = {
            "signal": day,
            "codes": ",".join(event["signals"]),
            "cluster": event["cluster"],
            "prior_signal": last_base["signal"] if last_base else None,
            "prior_add": last_base["planned_add"] if last_base else None,
            "prior_first_eligible": last_base["first_eligible"] if last_base else None,
            "round": round_id,
            "role": "",
            "accepted": False,
            "filled": False,
        }
        audit.append(decision)
        if rotated and live:
            decision["action"] = "本轮已换入一次；仍有" + "、".join(
                str(p["signal"].date()) + p["leg"] + p["status"] for p in live
            )
            continue
        if last_base and day < last_base["first_eligible"]:
            decision["status"] = "cooldown"
            decision["action"] = "上次首仓的补仓及随后三个交易日冷却期"
            continue
        role = "轮内换入" if live else "轮首"
        number = round_id if live else round_id + 1
        expiry, add_expiry = market.expiries(i, OPEN_ONLY)
        add_i = days.searchsorted(following + pd.Timedelta(days=delay))
        eligible_i = add_i + cooldown + 1
        if eligible_i >= len(days) or days[add_i] >= add_expiry:
            raise ValueError("Add outside calendar or contract life")
        action = rotate_base(last_base, day, following) if live else "本轮首仓"
        base = book.order(event, "信号仓", i, expiry)
        base.update(
            planned_add=days[add_i],
            add_expiry=add_expiry,
            first_eligible=days[eligible_i],
            round=number,
            role=role,
        )
        decision.update(accepted=True, round=number, role=role, action=action)
        pending = base, decision
    return book.positions, audit
