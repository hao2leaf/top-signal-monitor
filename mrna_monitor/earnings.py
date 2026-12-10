"""Earnings are annotations, never entry features."""
import logging
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yfinance as yf


def earnings_dates(symbol, limit=100):
    try:
        frame = yf.Ticker(symbol).get_earnings_dates(limit=limit)
        if frame is None or frame.empty:
            return [], []
        idx = pd.DatetimeIndex(frame.index)
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York")
        days = [d.date().isoformat() for d in idx]
        reported = frame.get("Reported EPS", pd.Series(index=frame.index, dtype=float)).notna()
        return sorted(set(days)), sorted({d for d, actual in zip(days, reported) if actual})
    except Exception as exc:  # noqa: BLE001 - earnings are optional for every provider failure.
        logging.getLogger(__name__).warning("Earnings calendar unavailable (%s)", type(exc).__name__)
        return [], []


def upcoming_text(symbol, day, horizon):
    dates, _ = earnings_dates(symbol, 12)
    end = (pd.Timestamp(day) + timedelta(days=horizon)).date().isoformat()
    upcoming = [d for d in dates if day <= d <= end]
    value = "、".join(upcoming) or ("该窗口无已列日期" if any(d > end for d in dates) else "未知")
    return f"未来 {horizon} 个自然日财报日：{value}"


def verified_release_dates(config):
    source = config["path_study"].get("verified_earnings_csv")
    if not source:
        return []
    releases = pd.read_csv(Path(source), dtype=str)
    releases = releases.loc[releases["symbol"] == config["symbol"]]
    return sorted(set(pd.to_datetime(releases["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")))


class EventCalendar:
    def __init__(self, cfg, earnings):
        labels = defaultdict(set)
        self.earnings = sorted(set(earnings) | {str(d) for d in cfg["earnings_overrides"]})
        self.covered = {pd.Period(d, freq="Q") for d in self.earnings}
        for d in self.earnings:
            labels[d].add("财报")
        for d in cfg["fixed_events"] + cfg["additional_events"]:
            labels[str(d)].add("配置事件")
        self.labels = labels
        self.dates = sorted(labels)
        self.classify = lru_cache(maxsize=8192)(self._classify)

    def _classify(self, start, end):
        inside = self.dates[bisect_left(self.dates, start):bisect_right(self.dates, end)]
        tags = ", ".join(d + ":" + "/".join(sorted(self.labels[d])) for d in inside)
        if tags:
            return "事件", tags
        complete = all(q in self.covered for q in pd.period_range(start, end, freq="Q"))
        return ("无事件" if complete else "财报覆盖未知"), ""
