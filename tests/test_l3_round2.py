import pandas as pd

from mrna_monitor import state as engine
from mrna_monitor.config import load_config
from mrna_monitor.l3_mail import digest_line, mail_route


def test_close_reset_runs_after_original_l2_and_before_l3_then_needs_fresh_l2(
    monkeypatch,
):
    cfg = load_config()
    cfg["level_reset_below_sma200"] = True
    cfg["path_study"]["historical"] = True
    days = pd.bdate_range("2025-03-03", periods=5)
    bars = pd.DataFrame(
        {
            "Close": [100.0, 99.0, 101.0, 101.0, 101.0],
            "High": 110.0,
            "sma200": 100.0,
            "distance60": 0.2,
            "swing_id": ["a", "b", "b", "b", "c"],
            "inject_t": [False, True, False, True, True],
        },
        index=days,
    )
    monkeypatch.setattr(engine, "overheat_signals", lambda *args: [])
    monkeypatch.setattr(
        engine, "arming_status", lambda frame, i, s, *a: (s["armed"], None)
    )
    monkeypatch.setattr(
        engine,
        "reversal_signals",
        lambda frame, i, *a: ["T2"] if frame.inject_t.iat[i] else [],
    )
    monkeypatch.setattr(engine, "confirmation_signals", lambda *args: ["C1"])
    s = engine.empty_state()
    s.update(
        current_level=2,
        armed=True,
        armed_signals=["O1", "O2"],
        armed_since="2025-02-28",
    )
    engine.process_close(bars, 0, s, cfg)
    assert s["current_level"] == 2 and s["armed"]  # equality
    s["level2_events"].append(
        {
            "date": days[0].date().isoformat(),
            "status": "active",
            "signal_high": 98.0,
            "signals": ["T1"],
        }
    )
    hits = engine.process_close(bars, 1, s, cfg)
    assert [e["type"] for e in hits] == ["invalidation", "level2"]
    assert s["current_level"] == 0 and not s["armed"] and not s["armed_since"]
    assert (
        s["level2_events"][-1]["signals"] == ["T2"] and "C1" not in s["fired_signals"]
    )
    for i in (2, 3):
        engine.process_close(bars, i, s, cfg)
        assert s["current_level"] == 0
    hits = engine.process_close(bars, 4, s, cfg)
    assert [e["type"] for e in hits] == ["level2", "level3"]
    assert s["level2_events"][-1]["swing_id"] == "c" and s["current_level"] == 3
    assert not engine.process_close(bars, 4, s, cfg)


def test_mail_modes_only_classify_completed_candidates():
    assert mail_route("all", 2, "cooldown", False) == "standalone"
    assert mail_route("cluster_or_fill", 1, "cooldown", False) == "standalone"
    assert mail_route("cluster_or_fill", 2, "filled", False) == "standalone"
    assert mail_route("cluster_or_fill", 3, "cooldown", True) == "standalone"
    assert mail_route("cluster_or_fill", 4, "ordered", False) == "standalone"
    assert mail_route("cluster_or_fill", 4, "ordered", False, awaiting_exit=True) == "pending_open"
    assert mail_route("cluster_or_fill", 4, "cooldown", False) == "digest"
    assert (
        digest_line(4, "cooldown", "cluster_position_open")
        == "同簇第 4 次，未开仓，原因 = cooldown / cluster_position_open"
    )


def test_monitor_routes_only_smtp_after_bookkeeping_and_retries_deferred_fill(
    tmp_path, monkeypatch
):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import numpy as np

    from mrna_monitor import earnings, notifier, paper, runtime

    cfg = load_config()
    cfg["path_study"]["effective_from"] = "2020-01-01"
    sessions = runtime._market_schedule(
        cfg, pd.Timestamp("2025-04-01").date(), pd.Timestamp("2025-06-18").date()
    ).index
    closes = 100 + np.sin(np.arange(len(sessions)))
    frame = pd.DataFrame(
        {
            "Close": closes,
            "Open": closes + 0.1,
            "High": closes + 1,
            "Low": closes - 1,
            "sma200": 90.0,
        },
        index=sessions,
    )
    signals = {"2025-06-02", "2025-06-03", "2025-06-17"}

    def formula(frame, i, s, cfg, **_observer):
        day = str(frame.index[i].date())
        s["last_processed_date"] = day
        if day not in signals:
            return []
        s["signal_log"].append({"date": day, "signal": "C1", "status": "triggered"})
        return [{"date": day, "signals": ["C1"], "type": "level3"}]

    def paper_entry(s, f, codes, cfg):
        day = str(f.index[-1].date())
        if day == "2025-06-02":
            s["paper_l3"].append({"date": day, "codes": codes})
            return True
        s["paper_last_skip"] = "cluster_position_open"
        return False

    monkeypatch.setattr(
        runtime, "_fetch_frame", lambda cfg, mode, day: frame.loc[: str(day)].copy()
    )
    monkeypatch.setattr(runtime, "add_indicators", lambda f, cfg: f)
    monkeypatch.setattr(runtime, "mark_weekly_final_sessions", lambda f, cal: f)
    monkeypatch.setattr(runtime, "process_close", formula)
    monkeypatch.setattr(paper, "prepare_entry", paper_entry)
    monkeypatch.setattr(paper, "mark_positions", lambda *args: [])
    monkeypatch.setattr(paper, "save_paper_report", lambda *args: None)
    monkeypatch.setattr(earnings, "upcoming_text", lambda *args: "财报日未知")
    final = {}

    def run_case(mode):
        sent = []
        other = []
        attempts = []
        directory = tmp_path / mode
        directory.mkdir()
        cfg["l3_alert_mode"] = mode
        cfg["state"]["path"] = str(directory / "state.json")
        cfg["reports"]["directory"] = str(directory)

        def smtp(_values, title, body):
            if day == "2025-06-18" and not attempts:
                attempts.append(day)
                raise OSError("mocked failure")
            sent.append((day, title))

        class Response:
            def raise_for_status(self):
                pass

        def bark(*args, **kwargs):
            other.append(day)
            return Response()

        monkeypatch.setattr(
            notifier.NotificationDispatcher, "_send_smtp", staticmethod(smtp)
        )
        monkeypatch.setattr(notifier.requests, "get", bark)
        dispatch = notifier.NotificationDispatcher({})
        dispatch.sessions = [("smtp", {}), ("bark", {"key": "mock"})]
        s = engine.empty_state()
        for when in sessions[sessions >= pd.Timestamp("2025-06-02")]:
            day = str(when.date())
            now = datetime.combine(
                when.date(), datetime.min.time(), tzinfo=ZoneInfo("America/New_York")
            )
            if day == "2025-06-18" and mode == "cluster_or_fill":
                from datetime import time

                import pytest
                local_open = datetime.combine(when.date(), time(9, 35), tzinfo=ZoneInfo("America/New_York"))
                monkeypatch.setattr(runtime, "NotificationDispatcher", lambda cfg: dispatch)
                assert runtime.run_monitor(cfg, "open", now=local_open.replace(hour=9, minute=29)) == "skipped"
                with pytest.raises(notifier.NotificationError):
                    runtime.run_monitor(cfg, "open", now=local_open)
                assert runtime.run_monitor(cfg, "open", now=local_open) == "open"
                assert runtime.run_monitor(cfg, "open", now=local_open) == "skipped"
                s = engine.load_state(cfg["state"]["path"])
                assert s["close_results"]["2025-06-17"]["l3_mail"]["exit_source"] == "2025-06-02"
            s = runtime._process_session(cfg, s, dispatch, "close", when.date(), now)
        expected = (
            ["2025-06-02", "2025-06-03", "2025-06-17"]
            if mode == "all"
            else ["2025-06-02", "2025-06-18"]
        )
        assert [d for d, _ in sent] == expected and other == ["2025-06-02"]
        if mode == "cluster_or_fill":
            assert "2025-06-17" in sent[-1][1]
            assert "同簇第 2 次，未开仓，原因 = cooldown / cluster_position_open" in (
                directory / "l3_daily_summary.md"
            ).read_text(encoding="utf8")
        final[mode] = (
            s["signal_log"],
            s["paper_l3"],
            {k: v["alerts"] for k, v in s["close_results"].items()},
        )

    run_case("all")
    run_case("cluster_or_fill")
    assert final["all"] == final["cluster_or_fill"]
