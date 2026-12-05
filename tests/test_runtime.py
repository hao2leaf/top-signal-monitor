from datetime import datetime, timezone

from mrna_monitor.runtime import resolve_scheduled_mode


CONFIG = {
    "market": {"timezone": "America/New_York"},
    "schedule": {
        "intraday_window_start": "15:10", "intraday_window_end": "15:35",
        "close_window_start": "16:20", "close_window_end": "16:50",
    },
}


def test_dst_and_standard_time_utc_schedules_map_to_the_same_local_windows():
    assert resolve_scheduled_mode(datetime(2026, 7, 8, 19, 20, tzinfo=timezone.utc), CONFIG) == "intraday"
    assert resolve_scheduled_mode(datetime(2026, 1, 8, 20, 20, tzinfo=timezone.utc), CONFIG) == "intraday"
    assert resolve_scheduled_mode(datetime(2026, 7, 8, 20, 30, tzinfo=timezone.utc), CONFIG) == "close"
    assert resolve_scheduled_mode(datetime(2026, 1, 8, 21, 30, tzinfo=timezone.utc), CONFIG) == "close"


def test_off_season_utc_cron_occurrences_are_skipped():
    assert resolve_scheduled_mode(datetime(2026, 1, 8, 19, 20, tzinfo=timezone.utc), CONFIG) is None
    assert resolve_scheduled_mode(datetime(2026, 7, 8, 21, 30, tzinfo=timezone.utc), CONFIG) is None
