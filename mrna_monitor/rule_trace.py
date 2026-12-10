"""Causal daily audit of the default warning, confirmation and paper-position gates."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from .paper import mark_positions, prepare_entry
from .path_options import Rule, UnavailableContract, open_contract, trend_ok
from .signals import confirmation_signals, regime_filter_status
from .state import empty_state, process_close, signal_swing_id

START, OOS, END = map(pd.Timestamp, ("2020-01-01", "2023-01-01", "2026-12-09"))
OUTPUT = Path("reports/l2_l3_variants")
WINDOWS = {
    "2021年7月下旬至8月上旬": ("2021-07-20", "2021-08-10"),
    "2021年9月至10月": ("2021-09-01", "2021-10-31"),
    "2024年6月至7月": ("2024-06-01", "2024-07-31"),
    "2025年12月中旬至2026年1月上旬": ("2025-12-15", "2026-01-10"),
    "2026年1月中旬": ("2026-01-12", "2026-01-23"),
    "2026年8月下旬至9月下旬": ("2026-08-20", "2026-09-30"),
    "2026年10月下旬至11月中旬": ("2026-10-20", "2026-11-20"),
}
REASONS = (
    "内部级别不足",
    "回撤不足",
    "SMA200未通过",
    "无C命中",
    "C代码本波段已用",
    "同簇有未平仓",
    "同日已有记录",
    "价差无法构建",
)


def audit_baseline(frame, cfg):
    """Indicators have pre-2020 history. Signal/portfolio state starts on the first 2020 bar."""
    cfg = deepcopy(cfg)
    cfg.pop("l2_l3_variants", None)
    cfg["path_study"]["historical"] = True
    state, paper = empty_state(), empty_state()
    model = json.loads(Path(cfg["path_study"]["model_file"]).read_text(encoding="utf8"))
    rule = Rule(
        **model["rules"][
            "L3_slope_on"
            if cfg["path_study"]["require_positive_slope"]
            else "L3_slope_off"
        ]
    )
    limit = cfg["thresholds"]["confirmation"]["min_high60_drawdown"]
    rows, l2s = [], []
    for i in range(len(frame)):
        day = frame.index[i]
        row = frame.iloc[i]
        today = day.date().isoformat()
        swing = signal_swing_id(row, today)
        raw = confirmation_signals(row, cfg["thresholds"])
        fresh = [
            c for c in raw if state["fired_signals"].get(c, {}).get("swing_id") != swing
        ]
        prior_level = state["current_level"]
        alerts = process_close(frame, i, state, cfg)
        l2 = next((a for a in alerts if a["type"] == "level2"), None)
        l3 = next((a for a in alerts if a["type"] == "level3"), None)
        inv = [
            e["date"]
            for e in state["level2_events"]
            if e.get("invalidated_date") == today
        ]
        lev = 0 if inv else prior_level
        if state["armed"]:
            lev = max(lev, 1)
        if l2:
            lev = max(lev, 2)
        flags = (
            lev >= 2,
            bool(row.distance60 >= limit),
            trend_ok(row, cfg["path_study"]["require_positive_slope"]),
            bool(fresh),
        )
        if bool(l3) != all(flags) or (l3 and l3["signals"] != fresh):
            raise ValueError(f"Daily audit differs from process_close: {today}")
        eligible = bool(row.Close > row.sma200 and row.distance60 >= 0.08)
        asof = frame.iloc[: i + 1]
        mark_positions(paper, asof)
        previous = paper.get("paper_last_signal")
        gap = cfg["backtest"]["study"]["cluster_gap"]
        cluster = (
            paper.get("paper_cluster")
            if previous and i - frame.index.get_loc(pd.Timestamp(previous)) <= gap
            else today
        )
        busy = any(
            b["cluster"] == cluster and b["status"] == "open" for b in paper["paper_l3"]
        )
        duplicate = any(b["date"] == today for b in paper["paper_l3"])
        feasible = True
        try:
            open_contract(
                today,
                row.Close,
                row.Low,
                row.rv20,
                rule,
                model["iv"],
                model["pricing"],
                model["rate"],
            )
        except UnavailableContract:
            feasible = False
        rec = bool(l3 and prepare_entry(paper, asof, l3["signals"], cfg))
        if rec != bool(l3 and not busy and not duplicate and feasible):
            raise ValueError(f"Paper checks disagree on {today}")
        failures = [name for name, p in zip(REASONS[:3], flags[:3]) if not p]
        if not flags[3]:
            failures.append(REASONS[4] if raw else REASONS[3])
        if busy:
            failures.append(REASONS[5])
        if duplicate:
            failures.append(REASONS[6])
        if not feasible:
            failures.append(REASONS[7])
        last = state["level2_events"][-1] if state["level2_events"] else {}
        rows.append(
            {
                "date": day,
                "investigation_window": "+".join(
                    k for k, (a, b) in WINDOWS.items() if a <= today <= b
                ),
                "split": "train" if day < OOS else "oos",
                "universe": eligible,
                "swing_id": swing,
                "open": row.Open,
                "high": row.High,
                "low": row.Low,
                "close": row.Close,
                "sma200": row.sma200,
                "high60": row.high60,
                "drawdown60": row.distance60,
                "atr14": row.atr14,
                "armed": state["armed"],
                "prior_level": prior_level,
                "level_before_l3": lev,
                "end_level": state["current_level"],
                "g1_level": flags[0],
                "g2_depth": flags[1],
                "g3_sma200": flags[2],
                "g4_fresh_c": flags[3],
                **{c: c in raw for c in ("C1", "C2", "C3")},
                "raw_c": "+".join(raw),
                "unused_c": "+".join(fresh),
                "l2_codes": "+".join(l2["signals"]) if l2 else "",
                "last_l2_date": last.get("date", ""),
                "last_l2_status_asof": last.get("status", ""),
                "last_l2_invalidated_asof": last.get("invalidated_date", ""),
                "invalidations_today": "+".join(inv),
                "candidate": bool(l3),
                "candidate_codes": "+".join(fresh) if l3 else "",
                "hypothetical_cluster": cluster,
                "same_cluster_open": busy,
                "same_day_record": duplicate,
                "spread_unavailable": not feasible,
                "paper_check_reached": bool(l3),
                "paper_recorded": rec,
                "first_blocker": failures[0] if failures else "已记录",
                "sole_blocker": failures[0] if len(failures) == 1 else "",
                "all_blockers": "+".join(failures),
            }
        )
        if l2:
            _, metrics = regime_filter_status(row, cfg)
            future = frame.iloc[i + 1 : i + 21]
            full = len(future) == 20
            l2s.append(
                {
                    "date": day,
                    "split": rows[-1]["split"],
                    "swing_id": swing,
                    "codes": "+".join(l2["signals"]),
                    "armed": state["armed"],
                    "strength": "强" if state["armed"] else "弱",
                    "growth_pass": metrics["growth_ok"],
                    "high52_pass": metrics["near_52w_high"],
                    "close": row.Close,
                    "signal_high": row.High,
                    **{
                        f"ret{n}": frame.Close.iat[i + n] / row.Close - 1
                        if i + n < len(frame)
                        else np.nan
                        for n in (5, 10, 20)
                    },
                    "mfe20": max(0, future.High.max() / row.Close - 1)
                    if full
                    else np.nan,
                    "mae20": min(0, future.Low.min() / row.Close - 1)
                    if full
                    else np.nan,
                    "take_profit_hit": float(future.High.max() <= row.High * 1.05)
                    if full
                    else np.nan,
                }
            )
    lookup = {e["date"]: e for e in state["level2_events"]}
    for event in l2s:
        frozen = lookup[event["date"].date().isoformat()]
        event.update(
            status=frozen["status"],
            invalidated_date=frozen.get("invalidated_date", ""),
            invalidated=(
                float(frozen["status"] == "invalidated")
                if frozen["status"] != "active"
                or frame.index.get_loc(event["date"]) + 10 < len(frame)
                else np.nan
            ),
        )
    return pd.DataFrame(rows).set_index("date"), pd.DataFrame(l2s), paper
