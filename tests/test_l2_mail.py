from datetime import datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from mrna_monitor import earnings, runtime
from mrna_monitor.config import load_config
from mrna_monitor.notifier import NotificationDispatcher
from mrna_monitor.state import empty_state, load_state, process_close


def candles():
    return pd.DataFrame(
        {"Open": [100., 104., 104., 85.], "High": [105., 105., 105., 90.],
         "Low": [95., 95., 95., 84.], "Close": [100., 99., 98., 86.],
         "distance60": [.02, .03, .04, .18], "below20_streak": [0, 0, 0, 2],
         "sma50": 100., "return60": 0., "high52w": 200., "sma200": 80., "swing_id": "A"},
        index=pd.bdate_range("2026-12-08", periods=4),
    )


@pytest.mark.parametrize(("high", "average", "ret", "near", "growth"), [
    (120., 100., .40, False, False),
    (120., 70., .40, False, True),
    (105., 100., .40, True, False),
    (105., 100., .80, True, True),
    (105., 70., .40, True, True),
])
def test_each_new_l2_is_published_and_explains_both_checks(high, average, ret, near, growth):
    config, state, frame = load_config(), empty_state(), candles()
    frame.loc[frame.index[1], ["high52w", "sma50", "return60"]] = [high, average, ret]
    event, = process_close(frame, 1, state, config)
    assert event["type"] == "level2" and event["signals"] == ["T3"]
    body = runtime._alert_body(event, frame.iloc[1], config)
    assert ("高点条件" + ("通过" if near else "未通过")) in body
    assert ("涨幅条件" + ("通过" if growth else "未通过")) in body
    assert ("L2 参考筛选" + ("通过" if near and growth else "未通过")) in body
    assert f"{(high - 99) / high:.2%}" in body and f"{ret:.2%}" in body
    assert "15.00%" in body and "30.00%" in body and "80.00%" in body


def test_l2_screen_uses_config_and_reports_missing_measurements():
    config = load_config()
    config["regime_filter"].update(min_return=.75, max_distance_from_52w_high=.12)
    body = runtime._l2_screen_text(pd.Series({"Close": 99., "sma50": 98.}), config)
    assert "12.00%" in body and "75.00%" in body and "数据不足" in body
    assert "高点条件未通过" in body and "涨幅条件未通过" in body


def test_l2_dedup_on_regime_change_and_same_l3_in_both_modes():
    config, frame = load_config(), candles()
    frame.loc[frame.index[2], ["high52w", "return60"]] = [105., .9]
    histories = []
    for filtered in (False, True):
        state = empty_state()
        histories.append([[(e["type"], e["signals"]) for e in
                           process_close(frame, i, state, config, filter_l2_for_backtest=filtered)]
                          for i in (1, 2, 3)])
    assert histories == [
        [[("level2", ["T3"])], [], [("level3", ["C1"])]],
        [[], [("level2", ["T3"])], [("level3", ["C1"])]],
    ]


@pytest.mark.parametrize("confirmed", [True, False])
def test_smtp_preview_and_close_with_failed_screen(tmp_path, monkeypatch, confirmed):
    cfg, frame = load_config(), candles().iloc[:2].copy()
    cfg["state"]["path"] = str(tmp_path / "state.json")
    cfg["reports"]["directory"] = str(tmp_path)
    cfg["notifications"] = {"smtp": cfg["notifications"]["smtp"]}
    monkeypatch.setenv("SMTP_HOST", "smtp.example.invalid")
    monkeypatch.setenv("SMTP_FROM", "from@example.invalid")
    monkeypatch.setenv("SMTP_TO", "to@example.invalid")
    smtp = Mock()
    monkeypatch.setattr(NotificationDispatcher, "_send_smtp", staticmethod(smtp))
    monkeypatch.setattr(runtime, "add_indicators", lambda data, _: data)
    monkeypatch.setattr(runtime, "mark_weekly_final_sessions", lambda data, _: data)
    monkeypatch.setattr(earnings, "upcoming_text", lambda *_: "财报日未知")
    def fetch(_, mode, day):
        result = frame.copy()
        if mode == "close" and not confirmed:
            result.loc[result.index[-1], "Close"] = 101.
        return result
    monkeypatch.setattr(runtime, "_fetch_frame", fetch)
    for hour, minute in ((15, 0), (15, 15), (16, 20), (16, 35)):
        runtime.run_monitor(cfg, now=datetime(2026, 12, 9, hour, minute, tzinfo=ZoneInfo("America/New_York")))
    assert smtp.call_count == 2
    (preview, conclusion) = [call.args for call in smtp.call_args_list]
    assert "【盘中预判】止盈/减仓提醒" in preview[1]
    assert ("【收盘确认】" if confirmed else "【未成立】") in conclusion[1]
    for _, _, body in (preview, conclusion):
        assert "T3" in body and "高点条件未通过" in body and "涨幅条件未通过" in body
    state = load_state(cfg["state"]["path"])
    assert state["close_results"]["2026-12-09"]["alerts"] == ({"level2": ["T3"]} if confirmed else {})
