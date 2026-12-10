"""Opening-only execution on the frozen L3 candidate stream."""

from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from itertools import product
from math import floor, isclose

import numpy as np
import pandas as pd

from .call_addon import OPEN_ONLY, CallAddonReplay
from .runtime import _market_schedule


@dataclass(frozen=True)
class Variant:
    family: str
    expiry_mode: str = "legacy"
    dte: int = 0
    strike_mult: float = 1.0
    step: float = 0.0
    stop: str = "none"
    add: str = "always"
    target: float = 0.0
    runner: float = 0.0
    activation: float = 0.0
    drop: float = 0.0
    cooldown: int = 0
    width: float = 0.0

    @property
    def key(self):
        if self.family in ("Baseline", "Strict"):
            return self.family + "_timed"
        parts = [self.family, self.expiry_mode]
        for field, value in asdict(self).items():
            if field in ("family", "expiry_mode"):
                continue
            if value and value not in ("none", "always"):
                parts.append(field + str(value).replace(".", "p"))
        return "_".join(parts)


def parameter_grid(v, incumbent_mult):
    a, b, c, d = (v[k] for k in "ABCD")
    for stop, add in product(a["stop_refs"], a["add_filters"]):
        yield Variant("A", strike_mult=incumbent_mult, stop=stop, add=add)
    for mode, days, mult, step, target in product(
        v["expiry_modes"],
        b["dtes"],
        b["moneyness"],
        v["strike_steps"],
        b["early_targets"],
    ):
        yield Variant("B", mode, days, mult, step, stop="low", target=target)
    for add in c["add_modes"]:
        cooldowns = v["entry_cooldown_days"] if add == "none" else [0]
        for mode, step, tp, runner, x, y, cooldown in product(
            v["expiry_modes"],
            v["strike_steps"],
            c["first_targets"],
            c["runner_targets"],
            c["trail_activations"],
            c["trail_drops"],
            cooldowns,
        ):
            yield Variant(
                "C",
                mode,
                c["dte"],
                c["moneyness"],
                step,
                stop="low",
                add=add,
                target=tp,
                runner=runner,
                activation=x,
                drop=y,
                cooldown=cooldown,
            )
    for mode, days, width, target, stop, add in product(
        v["expiry_modes"],
        d["dtes"],
        d["widths"],
        d["value_targets"],
        a["stop_refs"],
        a["add_filters"],
    ):
        yield Variant("D", mode, days, stop=stop, add=add, target=target, width=width)


def listed_expiries(days, start, end, mode):
    """Friday holiday moves to its preceding session, including a Friday after the target."""
    fridays = pd.date_range(start, end, freq="W-FRI")
    if mode == "monthly":
        fridays = fridays[(fridays.day >= 15) & (fridays.day <= 21)]
    idx = days.searchsorted(fridays, side="right") - 1
    return days[idx[idx >= 0]].unique()


def rounded_strike(spot, mult, step):
    raw = spot * mult
    return step * floor(raw / step + 0.5) if step else raw


class Market(CallAddonReplay):
    def __init__(self, frame, config, factor):
        super().__init__(frame, config)
        self.v = config["backtest"]["variants"]
        self.timing = config["backtest"]["timed_call"]
        self.book_terms["factor"] = factor
        max_days = max(
            *self.v["B"]["dtes"], *self.v["D"]["dtes"], self.v["C"]["dte"], self.add_dte
        )
        last = frame.index[-1] + pd.Timedelta(days=max_days + 10)
        self.schedule = _market_schedule(config, frame.index[0].date(), last.date())
        self.days = self.schedule.index
        self.listed = {
            m: listed_expiries(self.days, self.days[0], last, m)
            for m in self.v["expiry_modes"]
        }
        self.single_quote = lru_cache(maxsize=100_000)(self._single_quote)
        self.terms = lru_cache(maxsize=4096)(self._terms)
        self.low, self.close, self.open, self.atr, self.sma = (
            frame[k].to_numpy(dtype=float)
            for k in ("Low", "Close", "Open", "atr14", "sma20")
        )

    def _single_quote(self, idx, expiry, strike, opening):
        return self.mark(
            {**self.book_terms, "strikes": [strike]}, idx, expiry, opening=opening
        )[1:]

    def _terms(self, mode, dte, signal, entry, is_add):
        if mode == "legacy":
            return self.expiries(signal, OPEN_ONLY)[int(is_add)]
        target = self.days[entry] + pd.Timedelta(days=dte)
        choices = self.listed[mode]
        j = choices.searchsorted(target, side="right") - 1
        if j < 0 or choices[j] <= self.days[entry]:
            raise ValueError(f"No eligible {mode} expiry on {self.days[entry]}")
        return choices[j]

    def threshold(self, ref, i):
        if ref == "none":
            return -np.inf
        if ref == "low":
            return self.low[i]
        if ref == "low97":
            return self.low[i] * self.v["A"]["low_fraction"]
        if ref == "atr":
            return self.close[i] - self.v["A"]["atr_multiple"] * self.atr[i]
        raise ValueError(ref)

    def prices(self, i, expiry, strikes, opening):
        long_mid, long_slip = self.single_quote(i, expiry, strikes[0], opening)
        short_mid, short_slip = (
            self.single_quote(i, expiry, strikes[1], opening)
            if len(strikes) == 2
            else (0.0, 0.0)
        )
        return long_mid, short_mid, long_slip, short_slip


def decide_exit(case, engine, role, age, roi, peak, value, width, breached):
    if breached:
        return "结构止损"
    if case.family == "C":
        if role == "信号仓":
            return "第一张止盈" if roi > case.target else None
        if roi > case.runner:
            return "跑利润目标止盈"
        activated = peak >= case.activation or isclose(
            peak, case.activation, rel_tol=1e-12
        )
        retreat = peak - roi
        if activated and (
            retreat >= case.drop or isclose(retreat, case.drop, rel_tol=1e-12)
        ):
            return "回落止盈"
        if age >= engine.v["C"]["runner_max_days"]:
            return "时间止损"
        return None
    if case.family == "D":
        threshold = width * case.target
        if value >= threshold or isclose(value, threshold, rel_tol=1e-12):
            return "价差目标止盈"
        if age >= engine.v["D"]["max_calendar_days"]:
            return "时间止损"
        return None
    if case.family == "B" and age >= engine.v["B"]["max_calendar_days"]:
        return "时间止损"
    target = case.target if case.family == "B" else engine.early_profit
    if age < engine.hold:
        return "提前止盈" if roi > target else None
    return f"满{engine.hold}天后盈利" if roi > 0 else None


def simulate_leg(m, case, event, i, entry, role, rotate, planned, allowed):
    # A later eligible signal is consulted only at its own close and only for the first leg.
    day = m.days[entry]
    expiry = m.terms(case.expiry_mode, case.dte, i, entry, role == "补仓")
    mult = (
        1 + m.cfg["otm_fraction"] if case.expiry_mode == "legacy" else case.strike_mult
    )
    strike = rounded_strike(m.open[entry], mult, case.step)
    strikes = (strike, m.open[entry] * (1 + case.width)) if case.width else (strike,)
    a, b, fs, ss = m.prices(entry, expiry, strikes, True)
    debit = a - b + fs + ss
    if debit <= 0 or (case.width and strikes[1] <= strike):
        raise ValueError("Invalid opening debit or strike geometry")
    base = {
        "signal": m.days[i],
        "codes": event["codes"],
        "cluster": event["cluster"],
        "leg": role,
        "buy_signal": m.days[entry - 1],
        "scheduled_buy": day,
        "entry": day,
        "strike": strike,
        "short_strike": strikes[1] if case.width else None,
        "entry_spot": m.open[entry],
        "entry_long_mid": a,
        "entry_short_mid": b,
        "entry_long_slip": fs,
        "entry_short_slip": ss,
        "entry_mid": a - b,
        "entry_slip": fs + ss,
        "debit": debit,
        "expiry": expiry,
        "regular_from": day + pd.Timedelta(days=m.hold)
        if case.family in ("A", "B", "Baseline", "Strict")
        else None,
        "scheduled_sell": None,
        "sell_signal": None,
        "exit": None,
        "reason": None,
        "planned_add": m.days[planned] if planned is not None else None,
        "first_eligible": m.days[allowed],
        "status": "持仓中",
        "pnl_usd": None,
        "roi": None,
    }
    barrier = m.threshold(case.stop, i)
    base["stop_price"] = barrier if np.isfinite(barrier) else None
    shares = m.v["contract_shares"]
    peak = -np.inf
    changes = {}
    previous = 0.0
    width = strikes[-1] - strike
    for j in range(entry, min(len(m.frame), m.days.get_loc(expiry) + 1)):
        today = m.days[j]
        selling = base["scheduled_sell"] == today or today == expiry
        a, b, fs, ss = m.prices(j, expiry, strikes, selling)
        mid, fee = a - b, fs + ss
        cash = mid - fee
        if case.family == "Baseline":
            cash = max(0.0, cash)  # Historical zero-recovery convention.
        roi = cash / debit - 1
        mark = shares * (cash - debit)
        changes[today] = mark - previous
        previous = mark
        if selling:
            base.update(
                exit=today,
                scheduled_sell=today,
                exit_session="开盘",
                exit_spot=m.open[j],
                exit_mid=mid,
                exit_slip=mid - cash,
                exit_long_mid=a,
                exit_short_mid=b,
                exit_long_slip=fs,
                exit_short_slip=ss,
                proceeds=cash,
                roi=roi,
                pnl_usd=mark,
                status="已平仓",
                reason=base["reason"] or "到期日开盘",
                exit_day=(today - day).days,
                exit_trading_days=j - entry,
            )
            break
        peak = max(peak, roi)
        reason = decide_exit(
            case,
            m,
            role,
            (today - day).days,
            roi,
            peak,
            mid,
            width,
            m.close[j] < barrier,
        )
        base.update(last_mark=today, mark_roi=roi)
        if reason:
            base.update(
                reason=reason,
                sell_signal=today,
                signal_roi=roi,
                scheduled_sell=m.days[j + 1],
                status="待开盘卖出",
            )
        elif m.days[j + 1] == expiry:
            base.update(reason="到期日开盘", scheduled_sell=expiry, status="待开盘卖出")
        elif role == "信号仓" and rotate == today:
            base.update(
                reason="新信号换仓",
                sell_signal=today,
                signal_roi=roi,
                scheduled_sell=m.days[j + 1],
                status="待开盘卖出",
            )
    base.update(asof_pnl=previous, equity_changes=changes)
    return base


def entry_plan(m, case, candidates):
    result, audit = [], []
    eligible = 0
    for e in candidates:
        i = m.days.get_loc(e["signal"])
        if i < eligible:
            audit.append(
                {
                    "signal": e["signal"],
                    "accepted": False,
                    "first_eligible": m.days[eligible],
                    "action": "冷却期",
                }
            )
            continue
        entry = i + 1
        if case.add == "none":
            plan = None
            eligible = entry + case.cooldown
        else:
            plan = m.days.searchsorted(
                m.days[entry] + pd.Timedelta(days=m.timing["add_after_calendar_days"])
            )
            eligible = plan + m.timing["ignore_sessions_after_add"] + 1
        audit.append(
            {
                "signal": e["signal"],
                "accepted": True,
                "first_eligible": m.days[eligible],
                "action": "接纳",
            }
        )
        result.append((e, i, entry, plan, eligible))
    return result, audit


def simulate(m, case, candidates):
    plans, audit = entry_plan(m, case, candidates)
    audit_map = {a["signal"]: a for a in audit}
    legs = []
    for k, (e, i, entry, plan, allowed) in enumerate(plans):
        if entry >= len(m.frame):
            audit_map[e["signal"]]["action"] = "等候首仓开盘"
            continue
        next_signal = plans[k + 1][0]["signal"] if k + 1 < len(plans) else None

        buy = partial(
            simulate_leg,
            m,
            case,
            e,
            i,
            rotate=next_signal,
            planned=plan,
            allowed=allowed,
        )
        first = buy(entry, "信号仓")
        legs.append(first)
        if case.family == "C":
            legs.append(buy(entry, "跑利润仓"))
        if plan is None or plan >= len(m.frame):
            continue
        action = "买入补仓"
        if (
            case.add in ("stop", "stop_sma20")
            and (m.close[entry:plan] < m.threshold(case.stop, i)).any()
        ):
            action = "取消：此前收盘已破结构止损"
        elif case.add == "stop_sma20" and m.close[plan - 1] < m.sma[plan - 1]:
            action = "取消：前收低于SMA20"
        elif case.add == "after_first_profit" and not (
            first["exit"] is not None
            and first["exit"] < m.days[plan]
            and first["reason"] == "第一张止盈"
            and first["pnl_usd"] > 0
        ):
            action = "取消：前收时第一张尚未兑现止盈"
        audit_map[e["signal"]]["add_action"] = action
        if action == "买入补仓":
            legs.append(buy(plan, "补仓"))
    return legs, audit
