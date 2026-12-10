from copy import deepcopy

import pandas as pd

from mrna_monitor.config import load_config
from mrna_monitor.l3_mail import closing_mail, opening_mail
from mrna_monitor.l3_policy import reset_below_sma200


def test_sma200_mail_observes_actual_disarm_without_modifying_any_state():
    for close, armed, expected in [(100, True, 0), (99, False, 0), (99, True, 1)]:
        original = {
            "current_level": 2,
            "armed": armed,
            "armed_since": "2025-02-10",
            "armed_signals": ["O2"],
            "paper_l3": [{"status": "open"}],
        }
        observed = deepcopy(original)
        messages = []
        assert reset_below_sma200(original, close, 100) == reset_below_sma200(
            observed, close, 100, messages.append
        )
        assert original == observed and len(messages) == expected
        if expected:
            assert (
                messages[0]["level"] == 2 and messages[0]["armed_since"] == "2025-02-10"
            )
            reset_below_sma200(observed, close, 100, messages.append)
            assert len(messages) == 1


def test_eligible_repeat_without_a_live_base_sends_at_close_even_with_native_cluster_open():
    cfg = {**load_config(), "l3_alert_mode": "cluster_or_fill"}
    s = {
        "l3_mail_clock": {
            "last": "2025-06-10",
            "ordinal": 2,
            "cluster": "2025-06-02",
            "last_order": {"source": "2025-05-02", "expiry": "2025-05-23"},
        }
    }
    bar = pd.DataFrame({"Close": [100.0]}, index=pd.to_datetime(["2025-06-13"]))
    delivery = []
    item = closing_mail(
        s,
        bar,
        cfg,
        ["C1"],
        "cluster_position_open",
        lambda *args: delivery.append(args),
    )
    assert item["single_status"] == "ordered" and item["mail_phase"] == "close"
    assert len(delivery) == 1 and not s.get("l3_mail_pending")
    assert not opening_mail(s, bar, cfg, lambda *args: delivery.append(args))
    assert len(delivery) == 1


def test_monitor_sends_one_confirmed_smtp_disarm_and_keeps_the_book(
    tmp_path, monkeypatch
):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from mrna_monitor import runtime
    from mrna_monitor.state import empty_state

    cfg = load_config()
    cfg.pop("path_study", None)
    cfg.update(level_reset_below_sma200=True)
    cfg["state"]["path"] = str(tmp_path / "state.json")
    day = pd.Timestamp("2025-06-13")
    bars = pd.DataFrame({"Close": [99.0], "sma200": [100.0]}, index=[day])
    monkeypatch.setattr(runtime, "_fetch_frame", lambda *args: bars)
    monkeypatch.setattr(runtime, "add_indicators", lambda frame, cfg: frame)
    monkeypatch.setattr(runtime, "mark_weekly_final_sessions", lambda frame, cal: frame)

    def formula(frame, i, state, cfg, *, on_sma200_disarm=None):
        reset_below_sma200(
            state, frame.Close.iat[i], frame.sma200.iat[i], on_sma200_disarm
        )
        state["last_processed_date"] = str(day.date())
        return []

    monkeypatch.setattr(runtime, "process_close", formula)
    messages = []

    class Smtp:
        def for_email(self, smtp):
            assert smtp is True
            return self

        def send(self, title, body, **kw):
            messages.append((title, body))
            kw["on_sent"]("smtp")
            return True

    s = empty_state()
    s.update(
        armed=True, current_level=1, armed_since="2025-06-10", armed_signals=["O2"]
    )
    now = datetime(2025, 6, 13, 16, 15, tzinfo=ZoneInfo("America/New_York"))
    preview = runtime._process_session(cfg, s, Smtp(), "intraday", day.date(), now)
    assert preview["armed"] and not messages
    state = runtime._process_session(cfg, preview, Smtp(), "close", day.date(), now)
    runtime._process_session(cfg, state, Smtp(), "close", day.date(), now)
    assert len(messages) == 1 and "资格失效（收破 SMA200）" in messages[0][0]
    assert not state["armed"] and state["paper_l3"] == s["paper_l3"]
    assert not state["signal_log"] and not state["invalidations"]
