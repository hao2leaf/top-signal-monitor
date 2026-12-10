"""Route candidate mail from confirmed close decisions and observed opening exits."""

from math import isfinite

import pandas as pd


def mail_route(mode, ordinal, single_status, paper_filled, *, awaiting_exit=False):
    if mode == "all" or ordinal == 1 or single_status == "filled" or paper_filled:
        return "standalone"
    if single_status == "ordered":
        return "pending_open" if awaiting_exit else "standalone"
    return "digest"


def digest_line(ordinal, single_status, paper_status):
    reasons = " / ".join(dict.fromkeys(x for x in (single_status, paper_status) if x))
    return f"同簇第 {ordinal} 次，未开仓，原因 = {reasons}"


def session_dates(state):
    # Older state had no mail clock. Only confirmed C hits belong in the formula tape.
    return sorted(
        {
            s["date"]
            for s in state.get("signal_log", [])
            if s.get("status") == "triggered" and s.get("signal", "").startswith("C")
        }
    )


def save_digest(state, target):
    lines = ["# L3 当日汇总", ""]
    for day, result in sorted(state["close_results"].items(), reverse=True):
        item = result.get("l3_mail", {})
        if item.get("summary"):
            lines.append(f"- {day}　{'+'.join(item['codes'])}　{item['summary']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf8")
    temp.replace(target)


def advance_clock(clock, day, sessions, config, *, verdict=None):
    from .path_options import expiry_session

    last = clock.get("last")
    pos = sessions.get_loc(day)
    gap = config["backtest"]["study"]["cluster_gap"]
    ordinal = (
        clock["ordinal"] + 1
        if last and pos - sessions.get_loc(pd.Timestamp(last)) <= gap
        else 1
    )
    text = day.date().isoformat()
    clock.update(last=text, ordinal=ordinal)
    if ordinal == 1:
        clock["cluster"] = text
    if verdict is not None and not verdict["accepted"]:
        return ordinal, verdict.get("status", verdict["action"]), None
    if verdict is None and text < clock.get("first_eligible", ""):
        return ordinal, "cooldown", None
    bt = config["backtest"]
    timing = bt["timed_call"]
    dte = bt["three_week_call"]["dte_days"]
    expiry = expiry_session(text, dte)
    add_expiry = expiry_session(text, dte + bt["call_addon"]["extension_days"])
    following = sessions[pos + 1]
    add_i = sessions.searchsorted(
        following + pd.Timedelta(days=timing["add_after_calendar_days"])
    )
    if sessions[add_i] >= pd.Timestamp(add_expiry) or following >= pd.Timestamp(expiry):
        return ordinal, "outside_contract_life", None
    clock["first_eligible"] = (
        sessions[add_i + timing["ignore_sessions_after_add"] + 1].date().isoformat()
    )
    order = {"source": text, "day": str(following.date()), "expiry": str(expiry)[:10]}
    clock["last_order"] = order
    return ordinal, "ordered", order


def round_verdict(state, frame, config, codes):
    """Replay the connected sequence of recent formula dates up to this close, including adds."""
    from .call_addon import CallAddonReplay
    from .round_calls import replay_rounds

    today = frame.index[-1]
    cutoff = (
        config["backtest"]["three_week_call"]["dte_days"]
        + config["backtest"]["call_addon"]["extension_days"]
    )
    known = set(session_dates(state))
    known.update(
        d for d, r in state.get("close_results", {}).items() if r.get("l3_mail")
    )
    last = state.get("l3_mail_clock", {}).get("last_order")
    if last:
        known.add(last["source"])
    recent = [today]
    for d in sorted(
        (pd.Timestamp(d) for d in known if d < str(today.date())), reverse=True
    ):
        if (recent[-1] - d).days > cutoff:
            break
        recent.append(d)
    if len(recent) == 1:
        return {"accepted": True, "prior_signal": None}
    dates = list(reversed(recent))
    sample = frame.loc[dates[0] : today]
    events = [
        {"date": d, "cluster": str(d.date()), "signals": codes if d == today else []}
        for d in dates
    ]
    _, decisions = replay_rounds(
        CallAddonReplay(sample, config), events, config["backtest"]["timed_call"]
    )
    return decisions[-1]


def prior_order(state, source, config):
    """Recover an accepted base from a persisted round-two clock or close history."""
    from .path_options import expiry_session

    order = state.get("l3_mail_clock", {}).get("last_order")
    if order and order["source"] < source:
        return order
    for d, result in sorted(state.get("close_results", {}).items(), reverse=True):
        item = result.get("l3_mail", {})
        if d < source and item.get("single_status") in ("filled", "ordered"):
            return {
                "source": d,
                "expiry": expiry_session(
                    d, config["backtest"]["three_week_call"]["dte_days"]
                ),
            }
    return None


def replacing_open_base(frame, config, previous):
    """Price only the last accepted signal leg, through the candidate's own close."""
    from .call_addon import CallAddonReplay
    from .cluster_calls import OpenCallOrders
    from .timed_calls import rotate_base

    today = frame.index[-1]
    if not previous or pd.Timestamp(previous["expiry"]) <= today:
        return None
    bars = frame.loc[pd.Timestamp(previous["source"]) : today]
    if str(bars.index[0].date()) != previous["source"] or len(bars) < 2:
        raise ValueError("Missing prior single-call history at candidate close")
    market = CallAddonReplay(bars, config)
    orders = OpenCallOrders(market)
    source = bars.index[0]
    base = orders.order(
        {"date": source, "cluster": source, "signals": []},
        "信号仓",
        0,
        pd.Timestamp(previous["expiry"]),
    )
    for i in range(1, len(bars)):
        orders.at_open(i)
        if base["exit"] is not None:
            return None
        orders.mark_closes(i)
    following = market.days[len(bars)]
    rotate_base(base, today, following)
    assert base["scheduled_sell"] == following
    return {
        "signal": str(source.date()),
        "entry": str(base["entry"].date()),
        "expiry": previous["expiry"],
        "debit": base["debit"],
        "book": base["book"],
        "reason": base["reason"],
        "day": str(following.date()),
    }


def opening_mail(state, frame, config, send):
    """Only an observed sale releasing the previous signal leg can release a held email."""
    from .call_addon import CallAddonReplay
    from .cluster_calls import OpenCallOrders

    pending = state.get("l3_mail_pending")
    if not pending or pd.Timestamp(pending["day"]) > frame.index[-1]:
        return False
    source = pending["source"]
    prior = state["close_results"][source]["l3_mail"]
    closing_exit = pending.get("closing_exit")
    if closing_exit is None and prior["route"] == "pending_open":
        # Older deployed states waited for every buy. Re-evaluate that close under
        # the new routing policy without counting a buy as an opening sale.
        closing_exit = replacing_open_base(
            frame.loc[:source], config, prior_order(state, source, config)
        )
    if prior["route"] == "pending_open" and closing_exit:
        fill_day = pd.Timestamp(pending["day"])
        if closing_exit["day"] != pending["day"] or fill_day not in frame.index:
            raise ValueError("Missing scheduled opening exit session")
        i = frame.index.get_loc(fill_day)
        if i < 1 or not isfinite(frame.Open.iat[i]) or frame.Open.iat[i] <= 0:
            raise ValueError("Missing observed opening exit quote")
        market = CallAddonReplay(frame.iloc[i - 1 : i + 1], config)
        orders = OpenCallOrders(market)
        position = {
            **closing_exit,
            "entry": pd.Timestamp(closing_exit["entry"]),
            "expiry": pd.Timestamp(closing_exit["expiry"]),
            "exit": None,
            "scheduled_sell": fill_day,
        }
        orders.positions.append(position)
        orders.at_open(1)
        if position["exit"] != fill_day or not isfinite(position["proceeds"]):
            raise ValueError("Opening exit could not be verified")
        detail = f"{closing_exit['signal']} 信号仓已于 {pending['day']} 开盘平仓（{closing_exit['reason']}）"
        send(source, prior, detail)
        prior.update(
            route="standalone",
            mail_phase="open",
            mail_session=pending["day"],
            exit_source=closing_exit["signal"],
            exit_reason=closing_exit["reason"],
        )
    elif prior["route"] == "pending_open":
        prior.update(route="digest", summary="旧版待发记录，次日开盘没有释放前信号仓")
    del state["l3_mail_pending"]
    return True


def closing_mail(proposed, frame, config, codes, paper_status, send):
    """Classify this close using only the closing ledger and today's confirmed candidate."""
    from .runtime import _market_schedule

    today = frame.index[-1]
    day = str(today.date())
    if not codes:
        return None
    mode = config.get("l3_alert_mode", "all")
    clock = proposed.get("l3_mail_clock")
    history = (
        [] if clock is not None else [d for d in session_dates(proposed) if d < day]
    )
    if clock is None:
        clock = proposed["l3_mail_clock"] = {}
    start = min([day, *history, *([clock["last"]] if clock.get("last") else [])])
    sessions = _market_schedule(
        config, pd.Timestamp(start).date(), (today + pd.Timedelta(days=55)).date()
    ).index
    for d in history:
        advance_clock(clock, pd.Timestamp(d), sessions, config)
    previous = prior_order(proposed, day, config)
    verdict = None
    if config.get("level_reset_below_sma200") and mode == "cluster_or_fill":
        verdict = round_verdict(proposed, frame, config, codes)
        source = verdict.get("prior_signal")
        if source is None:
            previous = None
        else:
            from .path_options import expiry_session

            source = str(source.date())
            previous = {
                "source": source,
                "expiry": expiry_session(
                    source, config["backtest"]["three_week_call"]["dte_days"]
                ),
            }
    ordinal, single, order = advance_clock(
        clock, today, sessions, config, verdict=verdict
    )
    filled = paper_status == "filled"
    closing_exit = None
    if mode == "cluster_or_fill" and ordinal > 1 and not filled and order:
        closing_exit = replacing_open_base(frame, config, previous)
    route = mail_route(mode, ordinal, single, filled, awaiting_exit=bool(closing_exit))
    item = {
        "source": day,
        "codes": list(codes),
        "cluster": clock["cluster"],
        "ordinal": ordinal,
        "single_status": single,
        "paper_status": paper_status,
        "route": route,
        "close_route": route,
    }
    if route == "pending_open":
        proposed["l3_mail_pending"] = {**order, "closing_exit": closing_exit}
        item.update(
            exit_source=closing_exit["signal"], exit_reason=closing_exit["reason"]
        )
    elif route == "standalone":
        item.update(mail_session=day, mail_phase="close")
        if filled:
            detail = "模拟账本已开仓"
        elif ordinal == 1:
            detail = "簇首候选"
        elif order:
            detail = "收盘已接受单腿委托，计划下一交易日开盘入场"
        else:
            detail = "公式候选"
        send(day, item, detail)
    else:
        item["summary"] = digest_line(ordinal, single, paper_status)
    return item
