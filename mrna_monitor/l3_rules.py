"""Opt-in MRNA L2/L3 rules shared by the closing monitor and historical replay."""

from dataclasses import asdict, dataclass
from math import isfinite

import pandas as pd


@dataclass(frozen=True)
class RuleSwitches:
    eligibility_sessions: int = 0
    adaptive_floor: float = 0
    atr_multiple: float = 0
    strong_pullback: bool = False
    confirmation_entry: str = "off"
    cluster_add: bool = False
    label_l2_strength: bool = False

    def __post_init__(self):
        if (
            self.eligibility_sessions not in (0, 40, 60)
            or (self.adaptive_floor, self.atr_multiple)
            not in ((0, 0), (0.08, 2.5), (0.08, 3.0), (0.10, 2.5), (0.10, 3.0))
            or self.confirmation_entry not in ("off", "a", "b")
        ):
            raise ValueError("Unknown L2/L3 variant or parameter")
        for flag in (self.strong_pullback, self.cluster_add, self.label_l2_strength):
            if type(flag) is not bool:
                raise ValueError("Rule switches must be booleans")

    def overlay(self):
        return {"enabled": True, **asdict(self)}


def switches(cfg):
    data = cfg.get("l2_l3_variants", {})
    return (
        RuleSwitches(**{k: v for k, v in data.items() if k != "enabled"})
        if data.get("enabled") is True
        else None
    )


def eligibility(frame, i, state, hit, n):
    day = frame.index[i]
    if hit:
        state["l3_eligible_since"] = day.date().isoformat()
    since = state.get("l3_eligible_since")
    if since:
        anchor = frame.index.get_indexer([pd.Timestamp(since)])[0]
        if anchor < 0 or i - anchor >= n or frame.Close.iat[i] < frame.sma200.iat[i]:
            since = None
    state["l3_eligible"] = bool(since)
    if not since:
        state.pop("l3_eligible_since", None)
    return bool(since)


def depth_required(row, original, opts):
    if not opts or not opts.adaptive_floor:
        return original
    atr = getattr(row, "atr14", float("nan"))
    return (
        max(opts.adaptive_floor, opts.atr_multiple * atr / row.Close)
        if isfinite(atr) and row.Close > 0
        else float("inf")
    )


def strong_pullback(frame, i):
    if i < 10:
        return False
    row = frame.iloc[i]
    if not (
        row.sma20 > frame.sma20.iat[i - 10]
        and row.Close > row.sma50
        and row.Close > row.sma10
    ):
        return False
    recent = frame.iloc[i - 2 : i + 1]
    return bool((recent.Low <= recent.sma20 + 0.5 * recent.atr14).any())


def confirmation_action(frame, i, source_i, mode):
    """T+1 through T+5 closes. The source-bar ATR fixes the cancellation barrier."""
    age = i - source_i
    if not 1 <= age <= 5:
        return "pending" if age <= 0 else "expired"
    row = frame.iloc[i]
    source = frame.iloc[source_i]
    if row.Close < source.Low - source.atr14:
        return "breach"
    if row.Close > frame.High.iat[i - 1] or (
        row.Close > row.Open and row.Close > row.sma10
    ):
        return "confirmed"
    if age == 5:
        return "fallback" if mode == "b" else "expired"
    return "pending"


def cluster_gate(
    count, has_open, first_spot, candidate_close, candidate_atr, allow_add
):
    if allow_add and count >= 2:
        return "cluster_cap"
    if has_open:
        if (
            allow_add
            and count == 1
            and candidate_close <= first_spot - 1.5 * candidate_atr
        ):
            return "additional"
        return "cluster_open"
    return "available"


def l2_title(strength):
    return "止盈/减仓提醒" + (f"（{strength} L2）" if strength else "")
