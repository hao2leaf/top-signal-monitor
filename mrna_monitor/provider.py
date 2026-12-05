from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Optional

import pandas as pd


class MarketDataProvider(ABC):
    """Provider boundary: future Polygon/Alpaca/Tiingo adapters implement this API."""

    @abstractmethod
    def fetch_daily(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Return OHLCV rows indexed by session date, with Open/High/Low/Close/Volume."""

    @abstractmethod
    def fetch_intraday(self, symbol: str, session_date: date) -> pd.Series:
        """Return current session Open/High/Low/Close/Volume as a partial daily candle."""


class YFinanceProvider(MarketDataProvider):
    def __init__(self, timeout_seconds: int = 30):
        self.timeout_seconds = int(timeout_seconds)

    def fetch_daily(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        import yfinance as yf

        frame = yf.Ticker(symbol).history(
            start=start.isoformat(),
            end=end.isoformat(),
            interval="1d",
            auto_adjust=False,
            actions=False,
            prepost=False,
            repair=True,
            timeout=self.timeout_seconds,
        )
        return normalize_daily(frame)

    def fetch_intraday(self, symbol: str, session_date: date) -> pd.Series:
        import yfinance as yf

        frame = yf.Ticker(symbol).history(
            period="1d", interval="1m", auto_adjust=False, prepost=False, timeout=self.timeout_seconds
        )
        if frame.empty:
            raise RuntimeError("Yahoo Finance returned no intraday bars")
        frame = normalize_daily_index(frame)
        rows = frame.loc[frame.index.date == session_date]
        if rows.empty:
            raise RuntimeError("Yahoo Finance returned no bars for today's session")
        row = rows.iloc[-1]
        # The 1-minute history endpoint returns one-minute bars. Build a live
        # session candle, using the last traded price as a temporary close.
        return pd.Series(
            {
                "Open": rows["Open"].iloc[0],
                "High": rows["High"].max(),
                "Low": rows["Low"].min(),
                "Close": row["Close"],
                "Volume": rows["Volume"].fillna(0).sum(),
            },
            name=pd.Timestamp(session_date),
        )


def normalize_daily(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    frame = normalize_daily_index(frame)
    missing = {"Open", "High", "Low", "Close", "Volume"}.difference(frame.columns)
    if missing:
        raise ValueError("Provider response is missing columns: " + ", ".join(sorted(missing)))
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].copy()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.dropna(subset=["Open", "High", "Low", "Close"])


def normalize_daily_index(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    index = pd.DatetimeIndex(result.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York").tz_localize(None)
    result.index = index.normalize()
    return result


def create_provider(config: dict) -> MarketDataProvider:
    name = config["data"].get("provider", "yfinance").lower()
    if name == "yfinance":
        return YFinanceProvider(config["data"].get("timeout_seconds", 30))
    raise ValueError(
        "Unsupported provider {!r}; implement MarketDataProvider and register it in create_provider()".format(name)
    )
