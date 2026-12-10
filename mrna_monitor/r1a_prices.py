"""Validate cached exchange-session bars; fill missing US snapshots from the public Yahoo chart API."""

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def load_bars(path, exchange, end):
    frame = pd.read_csv(
        path, encoding="utf-8-sig", parse_dates=["Date"], index_col="Date"
    )[FIELDS]
    frame = frame.loc[:end]
    if frame.empty:
        raise ValueError(f"{path}: no bars through {end}")
    schedule = mcal.get_calendar(exchange).schedule(
        frame.index[0], pd.Timestamp(end) + pd.Timedelta(days=7)
    )
    expected = schedule.loc[:end].index
    if schedule.loc[expected[-1], "market_close"] > pd.Timestamp.now(tz="UTC"):
        raise ValueError(f"{path}: {expected[-1].date()} has not closed")
    if not frame.index.equals(expected):
        missing = expected.difference(frame.index).strftime("%Y-%m-%d").tolist()
        extra = frame.index.difference(expected).strftime("%Y-%m-%d").tolist()
        raise ValueError(
            f"{path}: unexpected trading dates. Missing {missing[:12]}, extra {extra[:12]}"
        )
    ohlc = frame[FIELDS[:4]]
    if (
        not np.isfinite(frame).all().all()
        or (ohlc <= 0).any().any()
        or (frame.Volume < 0).any()
        or not frame.High.eq(ohlc.max(axis=1)).all()
        or not frame.Low.eq(ohlc.min(axis=1)).all()
    ):
        raise ValueError(f"{path}: invalid OHLCV")
    return frame, schedule


def download_us(symbol, target, end, *, start="2018-10-01"):
    """Download a full replacement, verify it, then atomically publish the CSV."""
    start = max(start, "2025-02-24") if symbol == "SNDK" else start
    since = int(pd.Timestamp(start, tz="UTC").timestamp())
    until = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).timestamp())
    query = urlencode(
        {
            "period1": since,
            "period2": until,
            "interval": "1d",
            "events": "splits,div",
            "includePrePost": "false",
        }
    )
    errors = []
    for server in ("query1", "query2", "query1"):
        url = f"https://{server}.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}?{query}"
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25
            ) as response:
                raw = response.read()
            data = json.loads(raw)["chart"]["result"][0]
            meta = data["meta"]
            if (meta["symbol"], meta["currency"], meta["dataGranularity"]) != (
                symbol,
                "USD",
                "1d",
            ):
                raise ValueError(f"Unmatched market metadata for {symbol}")
            dates = pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert(
                meta["exchangeTimezoneName"]
            )
            frame = pd.DataFrame(
                data["indicators"]["quote"][0],
                index=dates.tz_localize(None).normalize(),
            )
            frame = (
                frame.rename(columns=str.title)[FIELDS]
                .rename_axis("Date")
                .loc[start:end]
            )
            target = Path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                dir=target.parent, suffix=".csv", delete=False
            ) as tmp:
                temp = Path(tmp.name)
            try:
                frame.to_csv(temp, lineterminator="\n")
                load_bars(temp, "NYSE", end)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
            source = {
                "symbol": symbol,
                "name": meta.get("longName"),
                "source": url,
                "currency": "USD",
                "timezone": meta["exchangeTimezoneName"],
                "first": str(frame.index[0].date()),
                "last": str(frame.index[-1].date()),
                "sessions": len(frame),
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "yahoo_splits": data.get("events", {}).get("splits", {}),
            }
            target.with_suffix(".source.json").write_text(
                json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            errors.append(f"{server}: {exc}")
            time.sleep(1)
    raise RuntimeError(f"{symbol}: " + " | ".join(errors))
