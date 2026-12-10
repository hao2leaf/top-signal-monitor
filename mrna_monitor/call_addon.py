"""Following-open execution of L3 calls, with at most one later-expiring additional call."""

from dataclasses import dataclass

import pandas as pd

from .path_options import expiry_session, quote
from .runtime import _market_schedule

PRIMARY, CONTROL = "信号日起算·补仓", "信号日起算·不补仓"


@dataclass(frozen=True)
class Scenario:
    name: str
    add: bool = True
    net_drawdown: bool = False
    first_from_entry: bool = False
    weekly: bool = False
    raw: bool = False
    expiry_at_open: bool = False


OPEN_ONLY = Scenario("不补仓·到期日开盘平仓", add=False, expiry_at_open=True)


SCENARIOS = (
    Scenario(PRIMARY),
    Scenario(CONTROL, add=False),
    Scenario("按净回收跌幅补仓", net_drawdown=True),
    Scenario("首张从买入日起算·补仓", first_from_entry=True),
    Scenario("首张从买入日起算·不补仓", add=False, first_from_entry=True),
    Scenario("邻近周五·补仓", weekly=True),
    Scenario("邻近周五·不补仓", add=False, weekly=True),
    Scenario("全部公式候选·补仓", raw=True),
    Scenario("全部公式候选·不补仓", add=False, raw=True),
)


class CallAddonReplay:
    def __init__(self, frame, config):
        self.frame = frame
        self.cfg = config["backtest"]["call_addon"]
        base = config["backtest"]["three_week_call"]
        self.dte = base["dte_days"]
        self.hold = base["profit_check_days"]
        self.early_profit = base["early_net_return"]
        self.add_dte = self.dte + self.cfg["extension_days"]
        if not (0 < self.cfg["add_from_day"] < self.hold < self.dte < self.add_dte):
            raise ValueError("Invalid entry, profit-check or expiry timing")
        if (
            not 0 < self.cfg["remaining_premium_fraction"] < 1
            or self.cfg["otm_fraction"] < 0
        ):
            raise ValueError("Invalid drawdown or strike fraction")
        pricing = config["path_study"]
        self.book_terms = {
            "rate": config["backtest"]["study"]["annual_rate"],
            "sign": 1,
            "factor": pricing["primary_iv"],
            "slip_fraction": pricing["slip_fraction"],
            "slip_min": pricing["slip_min"],
        }
        end = frame.index[-1] + pd.Timedelta(days=self.add_dte + 14)
        self.schedule = _market_schedule(config, frame.index[0].date(), end.date())
        self.days = self.schedule.index
        if not self.days[self.days <= frame.index[-1]].equals(frame.index):
            raise ValueError(
                "Price history must include every trading session without duplicates"
            )

    def expiries(self, signal_index, scenario):
        first_anchor = self.days[signal_index + int(scenario.first_from_entry)]
        add_anchor = self.days[signal_index]
        return (
            pd.Timestamp(
                expiry_session(
                    str(first_anchor.date()), self.dte, nearest_friday=scenario.weekly
                )
            ),
            pd.Timestamp(
                expiry_session(
                    str(add_anchor.date()), self.add_dte, nearest_friday=scenario.weekly
                )
            ),
        )

    def mark(self, book, index, expiry, *, opening):
        day = self.days[index]
        instant = self.schedule.at[day, "market_open" if opening else "market_close"]
        spot = float(self.frame["Open" if opening else "Close"].iat[index])
        rv = self.frame.rv20.iat[index - int(opening)]
        mid, slip = self.quote_at(book, spot, rv, expiry, instant)
        return spot, mid, slip

    def quote_at(self, book, spot, rv, expiry, instant):
        remaining = (self.schedule.at[expiry, "market_close"] - instant) / pd.Timedelta(
            days=1
        )
        return quote(book, spot, rv, remaining)

    def profit_exit(self, age, debit, proceeds):
        early = age < self.hold
        if proceeds > debit * (1 + self.early_profit if early else 1):
            return "提前止盈" if early else f"满{self.hold}天后盈利"
        return None

    def simulate_leg(self, decision_i, expiry, role, scenario):
        entry_i = decision_i + 1
        entry = self.days[entry_i]
        leg = {
            "leg": role,
            "buy_signal": self.days[decision_i],
            "scheduled_buy": entry,
            "expiry": expiry,
            "entry": None,
            "exit": None,
            "exit_session": None,
            "debit": None,
            "pnl_usd": None,
            "roi": None,
            "status": "待开盘买入",
            "drop_date": None,
            "sell_signal": None,
            "scheduled_sell": None,
        }
        if entry_i >= len(self.frame):
            return leg, None
        if entry > expiry:
            raise ValueError("Cannot open a call after its contract window")
        strike = float(self.frame.Open.iat[entry_i]) * (1 + self.cfg["otm_fraction"])
        book = {**self.book_terms, "strikes": [strike]}
        entry_spot, premium, slip = self.mark(book, entry_i, expiry, opening=True)
        debit = premium + slip
        if premium <= 0 or debit <= 0:
            raise ValueError(f"Nonpositive modeled call premium on {entry.date()}")
        leg.update(
            entry=entry,
            strike=strike,
            entry_spot=entry_spot,
            entry_mid=premium,
            entry_slip=slip,
            entry_iv=float(self.frame.rv20.iat[decision_i]) * book["factor"],
            debit=debit,
            regular_from=entry + pd.Timedelta(days=self.hold),
            status="持仓中",
        )
        add_i = None
        for i in range(entry_i, self.frame.index.searchsorted(expiry, side="right")):
            day = self.days[i]
            expiry_open = scenario.expiry_at_open and day == expiry
            spot, mid, slip = self.mark(book, i, expiry, opening=expiry_open)
            cash = max(0.0, mid - slip)
            age = (day - entry).days
            if not expiry_open:
                leg.update(last_mark=day, mark_roi=(cash - debit) / debit)
            if day == expiry:
                reason, session = (
                    ("到期日开盘", "开盘") if expiry_open else ("到期结算", "收盘")
                )
                exit_i = i
                if expiry_open:
                    leg["scheduled_sell"] = expiry
            elif (reason := self.profit_exit(age, debit, cash)) is not None:
                exit_i = i + 1
                leg.update(
                    sell_signal=day,
                    scheduled_sell=self.days[exit_i],
                    signal_roi=(cash - debit) / debit,
                    reason=reason,
                    status="待开盘卖出",
                )
                if exit_i >= len(self.frame):
                    break
                session = "开盘"
                spot, mid, slip = self.mark(book, exit_i, expiry, opening=True)
                cash = max(0.0, mid - slip)
            else:
                if (
                    role == "首张"
                    and scenario.add
                    and add_i is None
                    and self.cfg["add_from_day"] <= age < self.hold
                ):
                    fraction = cash / debit if scenario.net_drawdown else mid / premium
                    if fraction < self.cfg["remaining_premium_fraction"]:
                        add_i = i
                        leg.update(
                            drop_date=day,
                            drop_mid=mid,
                            drop_mid_fraction=mid / premium,
                            drop_net_roi=(cash - debit) / debit,
                        )
                continue
            leg.update(
                exit=self.days[exit_i],
                exit_session=session,
                exit_spot=spot,
                exit_mid=mid,
                exit_slip=mid - cash,
                proceeds=cash,
                reason=reason,
                status="已平仓",
                pnl_usd=100 * (cash - debit),
                roi=(cash - debit) / debit,
            )
            break
        if (
            scenario.expiry_at_open
            and leg["exit"] is None
            and leg["scheduled_sell"] is None
            and self.days[len(self.frame)] == expiry
        ):
            leg.update(status="待开盘卖出", scheduled_sell=expiry, reason="到期日开盘")
        if expiry <= self.frame.index[-1] and leg["exit"] is None:
            raise ValueError(f"Missing expiry settlement on {expiry.date()}")
        return leg, add_i

    def run(self, signals, scenario, calendar):
        campaigns, fills, last_in_cluster = [], [], {}
        for event in sorted(signals, key=lambda e: e["date"]):
            day = pd.Timestamp(event["date"])
            i = self.days.get_loc(day)
            entry_at = self.schedule.at[self.days[i + 1], "market_open"]
            expiry, add_expiry = self.expiries(i, scenario)
            campaign = {
                "scenario": scenario.name,
                "signal": day,
                "codes": ",".join(event["signals"]),
                "cluster": event["cluster"],
                "scheduled_entry": self.days[i + 1],
                "first_expiry": expiry,
                "extra_expiry": add_expiry,
                "full_window": add_expiry <= self.frame.index[-1],
                "blocked_by": None,
                "status": "待开盘买入",
                "added": False,
                "add_trigger": None,
                "exit": None,
                "debit_usd": 0.0,
                "realized_usd": 0.0,
                "pnl_usd": None,
                "roi": None,
                "event_group": None,
                "events": None,
            }
            campaigns.append(campaign)
            prior = last_in_cluster.get(event["cluster"])
            if prior and (prior[1] is None or prior[1] > entry_at):
                campaign.update(status="同簇跳过", blocked_by=prior[0])
                continue
            base, drop_i = self.simulate_leg(i, expiry, "首张", scenario)
            legs = [base]
            if drop_i is not None:
                extra, _ = self.simulate_leg(drop_i, add_expiry, "补仓", scenario)
                legs.append(extra)
                campaign.update(
                    add_trigger=self.days[drop_i], added=extra["entry"] is not None
                )
            for leg in legs:
                fills.append(
                    {
                        "scenario": scenario.name,
                        "signal": day,
                        "cluster": event["cluster"],
                        **leg,
                    }
                )
            paid = sum(100 * t["debit"] for t in legs if t["entry"] is not None)
            realized = sum(t["pnl_usd"] for t in legs if t["exit"] is not None)
            campaign.update(debit_usd=paid, realized_usd=realized)
            end_time = None
            if all(t["exit"] is not None for t in legs):
                end_time = max(
                    self.schedule.at[
                        t["exit"],
                        "market_open"
                        if t["exit_session"] == "开盘"
                        else "market_close",
                    ]
                    for t in legs
                )
                last_date = max(t["exit"] for t in legs)
                group, tags = calendar.classify(
                    str(base["entry"].date()), str(last_date.date())
                )
                campaign.update(
                    status="已平仓",
                    exit=last_date,
                    pnl_usd=realized,
                    roi=realized / paid,
                    event_group=group,
                    events=tags,
                )
            elif paid:
                campaign["status"] = "尚未全部平仓"
            last_in_cluster[event["cluster"]] = (day, end_time)
        return campaigns, fills
