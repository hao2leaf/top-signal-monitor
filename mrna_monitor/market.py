"""US exchange sessions and regular-session OHLCV. All indexes are exchange date labels."""

import json
from datetime import timedelta
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def calendar(config, start, end):
    return mcal.get_calendar(config["calendar"]).schedule(start_date=start, end_date=end)


def check_bars(bars, schedule, end):
    if bars.empty:
        raise ValueError("没有可用行情")
    expected = schedule.loc[bars.index[0]:end].index
    if not bars.index.equals(expected) or bars.index[-1] != pd.Timestamp(end):
        raise ValueError(f"行情交易日不完整，应覆盖至 {end}，实际至 {bars.index[-1].date()}")
    prices = bars[FIELDS[:4]]
    if (not np.isfinite(bars[FIELDS]).all().all() or prices.le(0).any().any()
            or bars.Volume.lt(0).any() or not bars.High.eq(prices.max(axis=1)).all()
            or not bars.Low.eq(prices.min(axis=1)).all()):
        raise ValueError("日线价格或成交量无效")
    return bars


def chart(symbol, params, *, intraday=False):
    failures = []
    query = urlencode({**params, "includePrePost": "false"})
    for host in ("query1", "query2"):
        try:
            url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}?{query}"
            request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
            with urlopen(request, timeout=22) as response:
                result = json.load(response)["chart"]["result"][0]
            if result["meta"]["symbol"].upper() != symbol or result["meta"]["currency"] != "USD":
                raise ValueError("返回的代码或币种不符")
            if result["meta"]["dataGranularity"] != ("1m" if intraday else "1d"):
                raise ValueError("返回的行情周期不符")
            index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
            bars = pd.DataFrame(result["indicators"]["quote"][0], index=index).rename(columns=str.title)[FIELDS]
            if not intraday:
                bars.index = bars.index.tz_localize(None).normalize()
            return bars
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            failures.append(f"{host}: {exc}")
    raise RuntimeError(f"{symbol} 行情读取失败，" + " / ".join(failures))


def prices(root, symbol, config, schedule, end, *, offline=False):
    snapshot = root / "data" / f"{symbol}.csv"
    if snapshot.is_file():
        cached = pd.read_csv(snapshot, index_col="Date", parse_dates=["Date"])[FIELDS]
        if offline or cached.index[-1] >= pd.Timestamp(end):
            return check_bars(cached.loc[:end], schedule, end)
    elif offline:
        raise FileNotFoundError(snapshot)
    start = pd.Timestamp(config["history_start"], tz="UTC")
    until = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    bars = chart(symbol, {"period1": int(start.timestamp()), "period2": int(until.timestamp()), "interval": "1d"})
    bars = bars.loc[:end]
    if snapshot.is_file() and (bars.empty or bars.index[0] > cached.index[0]):
        raise ValueError(f"{symbol} 返回的历史不含原有热身行情")
    return check_bars(bars, schedule, end)


def current_candle(symbol, day, schedule, now):
    bars = chart(symbol, {"range": "1d", "interval": "1m"}, intraday=True)
    session = schedule.loc[day]
    now = pd.Timestamp(now)
    bars = bars.loc[(bars.index >= session.market_open) & (bars.index < session.market_close) & (bars.index <= now)]
    bars = bars.dropna(subset=FIELDS[:4])
    if bars.empty or now - bars.index[-1] > timedelta(minutes=20):
        raise ValueError(f"{symbol} 缺少当日有效分钟行情")
    return pd.DataFrame([[bars.Open.iat[0], bars.High.max(), bars.Low.min(), bars.Close.iat[-1], bars.Volume.sum()]],
                        index=pd.DatetimeIndex([day]), columns=FIELDS)
