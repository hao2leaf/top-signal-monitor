from datetime import datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from mrna_monitor import cli, runtime
from mrna_monitor.config import load_config
from mrna_monitor.state import empty_state, load_state, process_close
from mrna_monitor.study import benchmark, build_trades, cluster_events, option_trade


@pytest.fixture
def config(tmp_path):
    cfg = load_config()
    cfg["state"]["path"] = str(tmp_path / "state.json")
    return cfg


def candles():
    frame = pd.DataFrame({
        "Open": [100, 104, 87, 83], "Close": [100, 99, 86, 82], "High": 105., "Low": 80.,
        "distance60": [0.01, 0.03, 0.149, 0.15], "below20_streak": [0, 0, 2, 3],
        "sma50": 100., "return60": 0., "high52w": 200., "swing_id": "same",
    }, index=pd.bdate_range("2024-02-05", periods=4))
    return frame


def test_hidden_l2_is_persisted_and_satisfies_next_l3_prerequisite(config):
    f, s = candles(), empty_state()
    assert process_close(f, 1, s, config, filter_l2_for_backtest=True) == []
    assert s["level2_events"][0]["signals"] == ["T3"] and s["current_level"] == 2
    assert process_close(f, 2, s, config, filter_l2_for_backtest=True) == []
    assert [e["signals"] for e in process_close(f, 3, s, config, filter_l2_for_backtest=True)] == [["C1"]]
    assert process_close(f, 3, s, config, filter_l2_for_backtest=True) == []


def test_l3_independent_of_current_regime_but_requires_internal_l2(config):
    f = candles()
    assert not process_close(f, 3, empty_state(), config)
    s = empty_state()
    s.update(current_level=2, level2_events=[{"date": "2024-02-05", "status": "active", "signal_high": 110}])
    assert [e["type"] for e in process_close(f, 3, s, config)] == ["level3"]


def test_previously_hidden_l2_can_be_published_once(config):
    f, s = candles(), empty_state()
    process_close(f, 1, s, config, filter_l2_for_backtest=True)
    f.iloc[2:, f.columns.get_loc("distance60")] = .02
    for col, val in {"Open": 110., "high52w": 90., "return60": .9}.items():
        f.iloc[2:, f.columns.get_loc(col)] = val
    assert [e["type"] for e in process_close(f, 2, s, config, filter_l2_for_backtest=True)] == ["level2"]
    assert process_close(f, 3, s, config, filter_l2_for_backtest=True) == []
    assert len(s["level2_events"]) == len(s["published_l2"]) == 1


def test_session_clustering_is_chained_and_independent_by_level():
    dates = pd.bdate_range("2024-01-02", periods=40)
    events = [{"level": l, "date": str(dates[i].date()), "signals": ["x"]} for l, i in
              [(2, 0), (3, 5), (2, 10), (2, 20), (2, 31)]]
    clusters = cluster_events(dates, events, 10)
    assert [(c["i"], c["hits"]) for c in clusters] == [(0, 3), (5, 1), (31, 1)]


def test_directional_holds_and_expiry_settlement(config):
    cfg = config["backtest"]["study"]
    dates = pd.bdate_range("2024-02-01", periods=120)
    close = np.linspace(100, 130, len(dates))
    f = pd.DataFrame({"Close": close, "High": close + 3., "Low": close - 4., "sma50": 100.,
                          "sma200": 100., "return60": .1, "rsi14": 55., "volume_ratio": 1.}, index=dates)
    events = [{"level": l, "date": str(dates[30].date()), "signals": ["x"]} for l in [2, 3]]
    trades, holds = build_trades(f, events, cfg)
    bear = next(h for h in holds if h["n"] == 20 and h["level"] == "L2")
    bull = next(h for h in holds if h["n"] == 20 and h["level"] == "L3")
    assert bull["directional"] == -bear["directional"] > 0
    assert bull["mae"] == bear["mfe"] and bull["mfe"] == bear["mae"]
    assert bull["mae"] == pytest.approx(1 - f.Low.iat[31] / f.Close.iat[30])
    assert bull["option_pnl"] == trades[1]["pnl"]
    opt = option_trade(f, 30, "L2", .5, cfg)
    assert opt["strike"] < f.Close.iat[30] and opt["pnl"] == pytest.approx(-100 * opt["premium"])
    assert pd.isna(option_trade(f, 118, "L3", .5, cfg)["pnl"])
    assert benchmark(f, [bull], cfg, np.random.default_rng(1)) == benchmark(f, [bull], cfg, np.random.default_rng(1))


def test_health_counts_sessions_across_holiday_and_alerts_once(config):
    dispatcher, s = Mock(), {"last_success_session": "2024-07-03", "monitoring_since": "2024-07-01"}
    zone = ZoneInfo("America/New_York")
    runtime.check_health(config, s, datetime(2024, 7, 8, 16, 30, tzinfo=zone), dispatcher)
    dispatcher.send.assert_not_called()
    for _ in range(2):
        runtime.check_health(config, s, datetime(2024, 7, 8, 18, tzinfo=zone), dispatcher)
    dispatcher.send.assert_called_once()


def test_intraday_failure_is_reported_once_and_is_not_success(config, monkeypatch):
    dispatcher = Mock()
    monkeypatch.setattr(runtime, "NotificationDispatcher", lambda _: dispatcher)
    monkeypatch.setattr(runtime, "_fetch_frame", Mock(side_effect=RuntimeError("no bars")))
    now = datetime(2024, 7, 8, 15, tzinfo=ZoneInfo("America/New_York"))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no bars"):
            runtime.run_monitor(config, "intraday", now)
    assert dispatcher.send.call_count == 1 and "盘中预判不可用" in dispatcher.send.call_args.args[0]
    state = load_state(config["state"]["path"])
    assert state["last_run_utc"] and not state.get("last_success_session")


def test_test_notify_bypasses_state_and_market(config, monkeypatch):
    dispatcher = Mock()
    monkeypatch.setattr(cli, "load_config", lambda _: config)
    monkeypatch.setattr(cli, "NotificationDispatcher", lambda _: dispatcher)
    monkeypatch.setattr(cli, "run_monitor", Mock(side_effect=AssertionError("monitor accessed")))
    assert cli.main(["--test-notify"]) == 0
    dispatcher.send.assert_called_once()
    assert dispatcher.send.call_args.kwargs == {"require_all": True}


def test_three_slots_reconcile_one_l3_preview_from_hidden_l2(config, monkeypatch):
    config["l3_alert_mode"] = "all"
    from mrna_monitor.state import save_state

    f, s = candles(), empty_state()
    process_close(f, 1, s, config)
    process_close(f, 2, s, config)
    save_state(config["state"]["path"], s)
    dispatcher = Mock()
    monkeypatch.setattr(runtime, "NotificationDispatcher", lambda _: dispatcher)
    monkeypatch.setattr(runtime, "_fetch_frame", lambda *_: f)
    monkeypatch.setattr(runtime, "add_indicators", lambda data, _: data)
    monkeypatch.setattr(runtime, "mark_weekly_final_sessions", lambda data, _: data)
    zone = ZoneInfo("America/New_York")
    for hour, minute in [(15, 0), (15, 15), (15, 30), (16, 20), (16, 35), (16, 50)]:
        runtime.run_monitor(config, "auto", datetime(2024, 2, 8, hour, minute, tzinfo=zone))
    assert [call.args[0] for call in dispatcher.send.call_args_list] == [
        "MRNA 【盘中预判】L3 短期反弹观察 2024-02-08", "MRNA 【收盘确认】L3 短期反弹观察 2024-02-08"]
    assert all("未验证，仅观察" in call.args[1] for call in dispatcher.send.call_args_list)
    state = load_state(config["state"]["path"])
    assert state["current_level"] == 3 and state["last_success_session"] == "2024-02-08"
