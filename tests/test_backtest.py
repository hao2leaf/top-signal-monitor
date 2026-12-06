from datetime import date

import pandas as pd
import pytest

from mrna_monitor import backtest


CONFIG = {
    "symbol": "MRNA",
    "market": {"timezone": "America/New_York", "calendar": "NYSE"},
    "data": {
        "timeout_seconds": 1,
        "retry_count": 1,
        "retry_delay_seconds": 0,
        "stooq_symbol": "mrna.us",
        "backtest_csv_fallback": "data/MRNA.csv",
    },
}


def _single_session_frame(session):
    return pd.DataFrame(
        {"Open": [99.0], "High": [101.0], "Low": [98.0], "Close": [100.0], "Volume": [1000]},
        index=pd.DatetimeIndex([pd.Timestamp(session)]),
    )


def test_fetch_history_tries_stooq_after_yfinance_and_does_not_use_csv(monkeypatch):
    expected = date(2024, 1, 5)
    calls = []
    monkeypatch.setattr(backtest, "_latest_completed_session", lambda *args, **kwargs: expected)
    monkeypatch.setattr(backtest, "_retry_fetch", lambda fetch, *args: fetch())

    def fail_yfinance(*args):
        calls.append("yfinance")
        raise RuntimeError("blocked")

    def stooq(*args):
        calls.append("Stooq")
        return _single_session_frame(expected)

    def local(*args):
        calls.append("local")
        raise AssertionError("CSV should not be tried after Stooq succeeds")

    monkeypatch.setattr(backtest, "_fetch_yfinance", fail_yfinance)
    monkeypatch.setattr(backtest, "_fetch_stooq", stooq)
    monkeypatch.setattr(backtest, "_read_local_csv", local)

    frame, source, latest = backtest.fetch_history(CONFIG, date(2024, 1, 1), expected)

    assert calls == ["yfinance", "Stooq"]
    assert source == "Stooq"
    assert latest == expected
    assert frame.index[-1].date() == expected


def test_fetch_history_uses_local_csv_only_after_both_remote_sources_fail(monkeypatch):
    expected = date(2024, 1, 5)
    calls = []
    monkeypatch.setattr(backtest, "_latest_completed_session", lambda *args, **kwargs: expected)
    monkeypatch.setattr(backtest, "_retry_fetch", lambda fetch, *args: fetch())

    def remote(name):
        def fail(*args):
            calls.append(name)
            raise RuntimeError("blocked")
        return fail

    def local(path):
        calls.append("local")
        return _single_session_frame(expected)

    monkeypatch.setattr(backtest, "_fetch_yfinance", remote("yfinance"))
    monkeypatch.setattr(backtest, "_fetch_stooq", remote("Stooq"))
    monkeypatch.setattr(backtest, "_read_local_csv", local)

    frame, source, latest = backtest.fetch_history(CONFIG, date(2024, 1, 1), expected)

    assert calls == ["yfinance", "Stooq", "local"]
    assert source.startswith("local CSV")
    assert latest == expected
    assert frame.index[-1].date() == expected


def test_excursion_metrics_measure_rise_before_low_and_60_session_fall():
    dates = pd.bdate_range("2024-01-02", periods=61)
    close = [100.0] * 61
    close[5], close[10], close[20], close[60] = 105.0, 110.0, 120.0, 95.0
    high = [101.0] * 61
    low = [99.0] * 61
    high[4] = 125.0
    high[25] = 140.0  # After the 60-session low; excluded from MAE path.
    low[10] = 80.0
    frame = pd.DataFrame({"Close": close, "High": high, "Low": low}, index=dates)
    event = {"date": dates[0].date().isoformat(), "price": 100.0}

    result = backtest._metric_for_event(frame, event, [5, 10, 20, 60], 60)

    assert result[5] == pytest.approx(5.0)
    assert result[10] == pytest.approx(10.0)
    assert result[20] == pytest.approx(20.0)
    assert result[60] == pytest.approx(-5.0)
    assert result["mae"] == pytest.approx(25.0)
    assert result["mfe"] == pytest.approx(20.0)
    assert result["followup_sessions"] == 60

