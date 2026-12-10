"""Opening fills for L3 calls and the historical cluster drawdown strategy."""

from collections import defaultdict

import pandas as pd

from .call_addon import OPEN_ONLY


class OpenCallOrders:
    """Book observed opening fills and independent next-open exits for L3 calls."""

    def __init__(self, market):
        self.market = market
        self.positions = []

    def order(self, event, role, i, expiry, ratio=None, *, scheduled_buy=None):
        day, following = self.market.days[i : i + 2]
        self.positions.append(
            {
                "signal": pd.Timestamp(event["date"]),
                "cluster": event["cluster"],
                "codes": ",".join(event["signals"]),
                "leg": role,
                "buy_signal": day,
                "scheduled_buy": following if scheduled_buy is None else scheduled_buy,
                "expiry": expiry,
                "drop_mid_fraction": ratio,
                "entry": None,
                "exit": None,
                "sell_signal": None,
                "scheduled_sell": None,
                "reason": None,
                "status": "待开盘买入",
            }
        )
        return self.positions[-1]

    def buy(self, position, i):
        market = self.market
        day = market.days[i]
        strike = float(market.frame.Open.iat[i]) * (1 + market.cfg["otm_fraction"])
        book = {**market.book_terms, "strikes": [strike]}
        spot, mid, fee = market.mark(book, i, position["expiry"], opening=True)
        if mid <= 0 or mid + fee <= 0 or day > position["expiry"]:
            raise ValueError(f"Invalid option purchase on {day.date()}")
        position.update(
            entry=day,
            entry_i=i,
            entry_spot=spot,
            strike=strike,
            book=book,
            entry_mid=mid,
            entry_slip=fee,
            debit=mid + fee,
            regular_from=day + pd.Timedelta(days=market.hold),
            status="持仓中",
        )

    def sell(self, position, i):
        day = self.market.days[i]
        spot, mid, fee = self.market.mark(
            position["book"], i, position["expiry"], opening=True
        )
        proceeds = max(0.0, mid - fee)
        position.update(
            exit=day,
            exit_session="开盘",
            exit_spot=spot,
            exit_mid=mid,
            exit_slip=mid - proceeds,
            proceeds=proceeds,
            scheduled_sell=day,
            pnl_usd=100 * (proceeds - position["debit"]),
            roi=proceeds / position["debit"] - 1,
            status="已平仓",
            reason=position["reason"] or "到期日开盘",
        )

    def at_open(self, i):
        day = self.market.days[i]
        for p in self.positions:
            if (
                p["entry"] is not None
                and p["exit"] is None
                and day in (p["scheduled_sell"], p["expiry"])
            ):
                self.sell(p, i)
        for p in self.positions:
            if p["entry"] is None and p["scheduled_buy"] == day:
                self.buy(p, i)

    def mark_closes(self, i):
        """Schedule next-open exits and return the open legs still eligible for other rules."""
        day, following = self.market.days[i : i + 2]
        held = []
        for p in self.positions:
            if p["entry"] is None or p["exit"] is not None:
                continue
            _, mid, fee = self.market.mark(p["book"], i, p["expiry"], opening=False)
            proceeds = max(0.0, mid - fee)
            age = (day - p["entry"]).days
            reason = self.market.profit_exit(age, p["debit"], proceeds)
            p.update(last_mark=day, mark_roi=proceeds / p["debit"] - 1)
            if reason:
                p.update(
                    sell_signal=day,
                    scheduled_sell=following,
                    reason=reason,
                    signal_roi=p["mark_roi"],
                    status="待开盘卖出",
                )
            elif following == p["expiry"]:
                p.update(
                    scheduled_sell=following, reason="到期日开盘", status="待开盘卖出"
                )
            else:
                held.append((p, mid))
        return held


class ClusterOrders(OpenCallOrders):
    """One independent cluster. Only actual opening fills consume its additional-call slot."""

    def __init__(self, market, settings, allow_add):
        super().__init__(market)
        self.delay = settings["min_elapsed_sessions"]
        self.week = pd.Timedelta(days=settings["max_elapsed_calendar_days"])
        self.restart = settings["restart_window_on_new_entry"]
        self.allow_add = allow_add
        if (
            not isinstance(self.delay, int)
            or self.delay < 0
            or self.week <= pd.Timedelta(0)
        ):
            raise ValueError("Invalid additional-call observation window")
        self.first_entry = None
        self.eligible = None
        self.used = False
        self.decisions = []

    def buy(self, position, i):
        super().buy(position, i)
        market = self.market
        day = market.days[i]
        if self.first_entry is None:
            self.first_entry = day
        if position["leg"] == "补仓":
            if self.used:
                raise ValueError("Second additional call in one cluster")
            self.used, self.eligible = True, None
        elif self.allow_add and not self.used:
            self.eligible = position
            anchor = day if self.restart else self.first_entry
            start_i = i + self.delay
            position.update(
                watch_from=market.days[start_i] if start_i < len(market.days) else None,
                watch_until=anchor + self.week,
            )

    def sell(self, position, i):
        super().sell(position, i)
        if self.eligible is position:
            self.eligible = None

    def close_marks(self, i):
        day = self.market.days[i]
        breach = None
        for p, mid in self.mark_closes(i):
            if (
                p is self.eligible
                and i - p["entry_i"] >= self.delay
                and day <= p["watch_until"]
            ):
                fraction = mid / p["entry_mid"]
                if fraction < self.market.cfg["remaining_premium_fraction"]:
                    breach = (p, fraction)
        return breach

    def new_signal(self, event, i, superseded_breach):
        market = self.market
        day, following = market.days[i : i + 2]
        active = [
            p for p in self.positions if p["entry"] is not None and p["exit"] is None
        ]
        bases = [p for p in active if p["leg"] == "信号仓"]
        extras = [p for p in active if p["leg"] == "补仓"]
        retired = self.eligible
        self.eligible = None
        replace = None
        if self.used:
            action = "开新仓，本簇已用补仓名额"
            if bases:
                oldest = bases[0]
                if (
                    oldest["scheduled_sell"] == following
                    or oldest["expiry"] == following
                ):
                    action = "旧信号仓原定同一开盘平仓，再开新仓"
                else:
                    replace = oldest["signal"]
                    oldest.update(
                        reason="同簇换仓",
                        sell_signal=day,
                        scheduled_sell=following,
                        status="待开盘卖出",
                    )
                    action = "平最早仍持有的信号仓，再开新仓"
        elif bases:
            action = (
                "开新仓，补仓资格转给新信号" if self.allow_add else "保留旧仓，再开新仓"
            )
        else:
            action = "开信号仓"
        self.decisions.append(
            {
                "signal": day,
                "cluster": event["cluster"],
                "ordinal": len(self.decisions) + 1,
                "scheduled_open": following,
                "action": action,
                "used_at_close": self.used,
                "old_bases": ",".join(str(p["signal"].date()) for p in bases),
                "live_extra": ",".join(str(p["signal"].date()) for p in extras),
                "new_can_add": self.allow_add and not self.used,
                "replaced": replace,
                "retired_eligibility": retired["signal"]
                if retired is not None
                else None,
                "superseded_drop": superseded_breach[1]
                if superseded_breach is not None
                else None,
            }
        )
        base_expiry, _ = market.expiries(i, OPEN_ONLY)
        self.order(event, "信号仓", i, base_expiry)

    def replay(self, events):
        market = self.market
        by_index = {market.days.get_loc(pd.Timestamp(e["date"])): e for e in events}
        last_signal_i = max(by_index)
        if last_signal_i >= len(market.frame):
            raise ValueError("L3 signal outside the observed sessions")
        for i in range(min(by_index), len(market.frame)):
            self.at_open(i)
            breach = self.close_marks(i)
            if i in by_index:
                self.new_signal(by_index[i], i, breach)
            elif breach is not None:
                base, fraction = breach
                source_i = market.days.get_loc(base["signal"])
                _, expiry = market.expiries(source_i, OPEN_ONLY)
                self.order(by_index[source_i], "补仓", i, expiry, fraction)
                self.eligible = None
            if i >= last_signal_i and all(
                p["exit"] is not None for p in self.positions
            ):
                break
        return self.positions, self.decisions


def replay_cluster_calls(market, events, settings, *, allow_add=True):
    groups = defaultdict(list)
    seen = set()
    for e in sorted(events, key=lambda event: event["date"]):
        if e["date"] in seen:
            raise ValueError(f"Duplicate L3 signal on {e['date']}")
        seen.add(e["date"])
        groups[e["cluster"]].append(e)
    positions, decisions = [], []
    for group in groups.values():
        legs, log = ClusterOrders(market, settings, allow_add).replay(group)
        positions.extend(legs)
        decisions.extend(log)
    return positions, decisions
