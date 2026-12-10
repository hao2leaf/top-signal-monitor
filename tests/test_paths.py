import json
from copy import deepcopy
from datetime import datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from mrna_monitor.config import load_config
from mrna_monitor.earnings import EventCalendar
from mrna_monitor.paper import mark_positions, prepare_entry
from mrna_monitor.path_options import (
    Rule,
    UnavailableContract,
    advance,
    open_contract,
    quote,
    rules,
    trend_ok,
)
from mrna_monitor.state import empty_state, load_state, process_close, save_state


def contract(tp="tp50", sl="signal_low", hold=10, kind="call"):
    cfg = load_config()["path_study"]
    rule = Rule(kind, 21, .50, tp, sl, hold)
    return open_contract("2026-12-09", 100., 98., .40, rule, 1.2, cfg, 0.)


def test_sma_gate_is_strict_and_optional_slope_does_not_consume_signal():
    config = load_config()
    # Isolate the original slope gate from R1a's independent level reset.
    config["level_reset_below_sma200"] = False
    config["path_study"]["require_positive_slope"] = True
    dates = pd.bdate_range("2026-12-09", periods=3)
    f = pd.DataFrame({"Close": [99., 101., 102.], "sma200": 100., "sma200_slope20": [1., 0., .1],
                          "distance60": .19, "below20_streak": 2, "High": 105., "Low": 95., "Open": 101.,
                          "swing_id": "a"}, index=dates)
    state = empty_state()
    state["current_level"] = 2
    for i in (0, 1):
        assert not process_close(f, i, state, config)
    assert sum(e["status"] == "blocked_by_sma200" for e in state["signal_log"]) == 2
    assert [e["type"] for e in process_close(f, 2, state, config)] == ["level3"]
    assert trend_ok(f.iloc[1], False)
    assert not trend_ok({"Close": 100., "sma200": 100.}, False)
    assert not trend_ok({"Close": 100.}, False)


def test_exit_alert_uses_strict_close_and_is_once_even_after_take_profit():
    b = dict(contract(), signals=["C1"], marks=[])
    b["status"] = "closed"
    state = {"paper_l3": [b]}
    idx = pd.to_datetime(["2026-12-10", "2026-12-11"])
    f = pd.DataFrame({"Close": [98., 97.99], "rv20": .4}, index=idx)
    assert mark_positions(state, f.iloc[:1]) == []
    exits = mark_positions(state, f)
    assert len(exits) == 1 and exits[0]["type"] == "l3_exit" and exits[0]["breach_day"] == "2026-12-11"
    assert mark_positions(state, f) == []


def test_stop_has_priority_over_simultaneous_profit_and_repeat_is_idempotent():
    b = contract()
    advance(b, "2026-12-10", 97., b["debit"] * 3, .1)
    assert b["reason"] == "信号低点止损"
    snapshot = deepcopy(b)
    advance(b, "2026-12-10", 101., 1., .1)
    assert b == snapshot


def test_partial_then_trailing_costs_and_remaining_quantity():
    b = contract("half_trail", "none")
    d = b["debit"]
    for date, net in [("2026-12-10", 2.1*d), ("2026-12-11", 2.4*d), ("2026-12-14", 1.85*d)]:
        advance(b, date, 105., net + .10, .10)
    assert [f["fraction"] for f in b["fills"]] == [.5, .5]
    assert b["reason"] == "跟踪止盈"
    assert b["roi"] == pytest.approx((2.1 + 1.85) / 2 - 1)


def test_expiry_and_spread_leg_costs():
    b = contract("tp100", "none", 20, kind="bull")
    assert b["strikes"][1] == 130 and b["entry_cost"] >= .20
    mid, cost = quote(b, 130., .4, 0)
    assert mid == pytest.approx(130. - b["strikes"][0])
    assert cost == pytest.approx(max(mid * .05, .10) + .10)
    assert quote(b, 100., .4, 10)[0] != quote(b, 100., .6, 10)[0]
    advance(b, b["expiry"], 100., 0., .20)
    assert b["reason"] == "实际持有到到期" and b["age"] < 20


def test_same_cluster_reentry_only_after_daily_close(tmp_path):
    config = load_config()
    cfg = config["path_study"]
    cfg["model_file"] = str(tmp_path / "model.json")
    template = contract()
    template["rule"].update(sl="signal_low", tp="tp100")
    (tmp_path / "model.json").write_text(json.dumps({
        "rules": {"L3_slope_off": template["rule"]}, "pricing": cfg, "iv": 1.2, "rate": 0., "train_end": "2022-12-31"}))
    state = empty_state()
    dates = pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11"])
    f = pd.DataFrame({"Close": [100., 101., 96.], "Low": [98., 99., 95.], "rv20": .4}, index=dates)
    assert prepare_entry(state, f.iloc[:1], ["C1"], config)
    mark_positions(state, f.iloc[:2])
    assert not prepare_entry(state, f.iloc[:2], ["C2"], config)
    assert mark_positions(state, f)
    assert prepare_entry(state, f, ["C3"], config)
    first, second = state["paper_l3"]
    assert first["status"] == "closed" and second["status"] == "open"
    assert first["cluster"] == second["cluster"] and len(first["marks"]) == 2


def test_fixed_grid_and_event_interval():
    cfg = load_config()["path_study"]
    assert len(list(rules(2, cfg["grid"]))) == 216
    assert len(list(rules(3, cfg["grid"]))) == 432
    events = EventCalendar(cfg, ["2020-05-07"])
    assert events.classify("2020-05-08", "2020-05-17")[0] == "无事件"
    assert events.classify("2020-05-08", "2020-05-18")[0] == "事件"
    assert events.classify("2020-07-01", "2020-07-02")[0] == "财报覆盖未知"


def test_unavailable_bull_spread_does_not_reverse_its_legs():
    cfg = load_config()["path_study"]
    with pytest.raises(UnavailableContract):
        open_contract("2020-03-13", 100., 95., 2.8, Rule("bull", 90, .50, "tp50", "none", 20),
                      1.5, cfg, 0.)


def test_missing_close_is_not_skipped_in_paper_ledger():
    book = dict(contract(), marks=[], signals=["C1"])
    frame = pd.DataFrame({"Close": [102.], "rv20": [.4]}, index=pd.to_datetime(["2026-12-11"]))
    with pytest.raises(ValueError, match="2026-12-10"):
        mark_positions({"paper_l3": [book]}, frame)
    assert book["marks"] == [] and book["age"] == 0


def test_published_l3_lifecycle(tmp_path, monkeypatch):
    from mrna_monitor import earnings, runtime

    config = load_config()
    config["l3_alert_mode"] = "all"  # Exercise the full preview and retraction lifecycle.
    config["reports"]["directory"] = str(tmp_path)
    path = str(tmp_path / "state.json")
    config["state"]["path"] = path
    s = empty_state()
    s["current_level"] = 2
    save_state(path, s)
    cfg = config["path_study"]
    cfg["model_file"] = str(tmp_path / "trained.json")
    (tmp_path / "trained.json").write_text(json.dumps({"rules": {"L3_slope_off": contract()["rule"]},
        "iv": 1.2, "rate": 0., "pricing": cfg, "train_end": "2022-12-31"}))
    idx = pd.bdate_range(end="2026-12-10", periods=40)
    close = [100. + (i % 3) for i in range(len(idx) - 2)] + [101., 96.]
    frame = pd.DataFrame({"Close": close, "Low": 98., "High": 105., "Open": 100., "sma200": 99.,
                              "distance60": .18, "below20_streak": 2, "swing_id": "wave"}, index=idx)
    dispatcher = Mock()
    monkeypatch.setattr(runtime, "NotificationDispatcher", lambda _: dispatcher)
    monkeypatch.setattr(runtime, "_fetch_frame", lambda _, mode, day: frame.loc[:str(day)].copy())
    monkeypatch.setattr(runtime, "add_indicators", lambda data, _: data)
    monkeypatch.setattr(runtime, "mark_weekly_final_sessions", lambda data, _: data)
    monkeypatch.setattr(earnings, "earnings_dates", lambda *args: (["2027-01-08"], []))
    zone = ZoneInfo("America/New_York")
    for mode, hour in [("intraday", 15), ("close", 17)]:
        runtime.run_monitor(config, mode, datetime(2026, 12, 9, hour, 20, tzinfo=zone))
        saved = load_state(path)
        if mode == "intraday":
            assert not saved["paper_l3"] and saved["provisional"][0]["paper_ticket"]["status"] == "pending_close"
        else:
            assert len(saved["paper_l3"]) == 1 and saved["paper_l3"][0]["status"] == "open"
    for _ in range(2):
        runtime.run_monitor(config, "close", datetime(2026, 12, 10, 17, 20, tzinfo=zone))
    titles = [c.args[0] for c in dispatcher.send.call_args_list]
    assert len(titles) == 3
    assert "【盘中预判】上升趋势回调买点" in titles[0] and "【收盘确认】上升趋势回调买点" in titles[1]
    assert "离场" in titles[2] and "2027-01-08" in dispatcher.send.call_args.args[1]
    assert load_state(path)["paper_l3"][0]["reason"] == "信号低点止损"
    assert "已平仓（1 笔）" in (tmp_path / "paper.md").read_text(encoding="utf8")
