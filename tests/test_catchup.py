from datetime import date, datetime
from pathlib import Path
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from mrna_monitor import cli, runtime
from mrna_monitor.config import load_config
from mrna_monitor.notifier import NotificationDispatcher, NotificationError
from mrna_monitor.state import load_state, save_state

NY = ZoneInfo("America/New_York")


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    config = load_config()
    config.pop("path_study")
    config["state"]["path"] = str(tmp_path / "state.json")
    dispatcher = Mock()
    monkeypatch.setattr(runtime, "NotificationDispatcher", lambda _: dispatcher)
    monkeypatch.setattr(runtime, "add_indicators", lambda frame, _: frame)
    monkeypatch.setattr(runtime, "mark_weekly_final_sessions", lambda frame, _: frame)
    def fetch(_, mode, day):
        return pd.DataFrame({"Close": [103.0], "High": [106.0]}, index=pd.to_datetime([day]))
    monkeypatch.setattr(runtime, "_fetch_frame", fetch)
    def close(frame, idx, state, _, **_observer):
        day = frame.index[idx].date().isoformat()
        state["last_processed_date"] = day
        return [{"type": "level2", "date": day, "signals": ["T3"]}]
    monkeypatch.setattr(runtime, "process_close", close)
    return config, dispatcher


def test_first_late_close_and_replays_do_not_write_or_send(monitor, monkeypatch):
    cfg, channel = monitor
    now = datetime(2026, 12, 10, 2, tzinfo=NY)
    assert runtime.run_monitor(cfg, now=now) == "close"
    path = cfg["state"]["path"]
    state = load_state(path)
    assert state["last_processed_date"] == "2026-12-09"
    assert state["close_results"]["2026-12-09"]["alerts"] == {"level2": ["T3"]}
    monkeypatch.setattr(runtime, "save_state", Mock(side_effect=AssertionError("duplicate write")))
    assert runtime.run_monitor(cfg, now=now) == "skipped"
    assert runtime.run_monitor(cfg, now=now, trade_date=date(2026, 12, 9)) == "already_processed"
    channel.send.assert_called_once()


def test_manual_target_fills_earlier_holes_and_preserves_later_days(monitor):
    cfg, channel = monitor
    now = datetime(2026, 12, 14, 20, tzinfo=NY)
    runtime.run_monitor(cfg, now=now, trade_date=date(2026, 12, 10))
    path = cfg["state"]["path"]
    assert list(load_state(path)["close_results"]) == ["2026-12-09", "2026-12-10"]
    runtime.run_monitor(cfg, "health", now)
    state = load_state(path)
    assert list(state["close_results"]) == ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"]
    titles = [call.args[0] for call in channel.send.call_args_list]
    assert sum("滞后" in t for t in titles) == 1
    assert len(set(titles)) == len(titles) == 5
    assert "close_lag_since" not in state


def test_half_day_holiday_and_open_session(monitor):
    cfg, channel = monitor
    path = cfg["state"]["path"]
    save_state(path, {"last_processed_date": "2026-12-23"})
    assert runtime.run_monitor(cfg, "close", datetime(2026, 12, 24, 12, 59, tzinfo=NY)) == "skipped"
    assert runtime.run_monitor(cfg, "close", datetime(2026, 12, 24, 13, tzinfo=NY)) == "close"
    assert runtime.run_monitor(cfg, now=datetime(2026, 12, 28, 9, tzinfo=NY)) == "skipped"
    assert list(load_state(path)["close_results"]) == ["2026-12-24"]
    channel.send.assert_called_once()


@pytest.mark.parametrize("target", ["2026-12-08", "2026-12-10", "2026-12-12", "2026-12-25"])
def test_invalid_manual_dates_leave_state_untouched(monitor, target):
    cfg, channel = monitor
    now = datetime(2026, 12, 10, 12, tzinfo=NY) if target == "2026-12-10" else datetime(2026, 12, 26, 8, tzinfo=NY)
    with pytest.raises(ValueError):
        runtime.run_monitor(cfg, now=now, trade_date=date.fromisoformat(target))
    assert not Path(cfg["state"]["path"]).exists()
    channel.send.assert_not_called()


def test_failed_day_stops_queue_and_lag_is_counted_from_close(monitor, monkeypatch):
    cfg, channel = monitor
    path = cfg["state"]["path"]
    save_state(path, {"last_processed_date": "2026-12-09", "last_success_session": "2026-12-11"})
    fetch = runtime._fetch_frame
    def fail(_, mode, day):
        if day == date(2026, 12, 11):
            raise RuntimeError("missing candle")
        return fetch(_, mode, day)
    now = datetime(2026, 12, 14, 20, tzinfo=NY)
    monkeypatch.setattr(runtime, "_fetch_frame", fail)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="missing candle"):
            runtime.run_monitor(cfg, now=now)
    assert load_state(path)["last_processed_date"] == "2026-12-10"
    monkeypatch.setattr(runtime, "_fetch_frame", fetch)
    runtime.run_monitor(cfg, now=now)
    assert load_state(path)["last_processed_date"] == "2026-12-14"
    titles = [c.args[0] for c in channel.send.call_args_list]
    assert sum("滞后" in t for t in titles) == sum("数据异常" in t for t in titles) == 1
    assert len(set(titles)) == len(titles)


def test_partial_delivery_retries_only_the_failed_channel(monitor, monkeypatch):
    cfg, _ = monitor
    sender = NotificationDispatcher({})
    sender.sessions = [("smtp", {}), ("bark", {"key": "test"})]
    email = Mock()
    monkeypatch.setattr(sender, "_send_smtp", email)
    bark = Mock(side_effect=[OSError("offline"), Mock()])
    monkeypatch.setattr("mrna_monitor.notifier.requests.get", bark)
    monkeypatch.setattr(runtime, "NotificationDispatcher", lambda _: sender)
    now = datetime(2026, 12, 9, 22, tzinfo=NY)
    with pytest.raises(NotificationError):
        runtime.run_monitor(cfg, now=now)
    assert load_state(cfg["state"]["path"])["last_processed_date"] is None
    runtime.run_monitor(cfg, now=now)
    runtime.run_monitor(cfg, now=now)
    email.assert_called_once()
    assert bark.call_count == 2


def test_cli_passes_trade_date(monkeypatch):
    run = Mock()
    monkeypatch.setattr(cli, "run_monitor", run)
    assert cli.main(["--trade-date", "2026-12-09"]) == 0
    assert run.call_args.kwargs["trade_date"] == date(2026, 12, 9)
