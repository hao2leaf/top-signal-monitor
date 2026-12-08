import argparse
import logging
from copy import deepcopy
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import requests
from matplotlib.patches import Rectangle

from .config import load_config
from .indicators import add_indicators, mark_weekly_final_sessions
from .provider import YFinanceProvider, normalize_daily
from .runtime import _market_schedule, _retry_fetch
from .signals import regime_filter_status
from .state import empty_state, process_close


LOGGER = logging.getLogger(__name__)

SIGNAL_FORMULAS = {
    "O1": "收盘价 / SMA50 - 1 ≥ 35%",
    "O2": "日 RSI ≥ 78 或周 RSI ≥ 80",
    "O3": "15 日涨幅 ≥ 40%",
    "O4": "周线连续收阳 ≥ 5 周",
    "O5": "ATR14 ≥ 1.5 × ATR14 的 60 日均值",
    "T1": "触及 20 日高点、收盘位置 ≤ 33%、量比 ≥ 1.5",
    "T2": "创 20 日新高后收盘低于前低，或看跌吞没",
    "T3": "高开 ≥ 3% 后收盘低于前收",
    "T4": "距 60 日高点 < 10%、单日跌 ≥ 7%、量比 ≥ 2",
    "T5": "低开 ≥ 2% 后收盘跌破前低",
    "T6": "创 20 日新高且 RSI 较前一波段高点低 ≥ 5",
    "T7": "盘中越过 key level 后收盘低于其 98%",
    "T8": "ARMED 后首次收盘低于 SMA10",
    "C1": "连续 2 个交易日收盘低于 SMA20",
    "C2": "更低波段高点成立后收盘跌破前波段低点",
    "C3": "周收盘低于 10 周均线",
}


def _float(value):
    try:
        number = float(value)
        return number if pd.notna(number) else None
    except (TypeError, ValueError):
        return None


def _latest_completed_session(config: dict, target_end: date, now: datetime = None) -> date:
    timezone = ZoneInfo(config.get("market", {}).get("timezone", "America/New_York"))
    local_now = now or datetime.now(timezone)
    if local_now.tzinfo is None:
        local_now = local_now.replace(tzinfo=timezone)
    else:
        local_now = local_now.astimezone(timezone)
    target = min(target_end, local_now.date())
    schedule = _market_schedule(config, target - timedelta(days=30), target)
    if schedule.empty:
        raise RuntimeError("No NYSE sessions found on or before {}".format(target.isoformat()))
    now_utc = pd.Timestamp(local_now).tz_convert("UTC")
    completed = schedule.loc[schedule["market_close"] <= now_utc]
    if completed.empty:
        raise RuntimeError("No completed NYSE session found on or before {}".format(target.isoformat()))
    return pd.Timestamp(completed.index[-1]).date()


def _normalise_csv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    result = frame.copy()
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = [column[0] if isinstance(column, tuple) else column for column in result.columns]
    by_lower = {str(column).strip().lower(): column for column in result.columns}
    date_column = next(
        (by_lower[name] for name in ("date", "datetime", "timestamp", "unnamed: 0") if name in by_lower),
        None,
    )
    if date_column is not None:
        result = result.set_index(date_column)
    rename = {}
    for canonical in ("Open", "High", "Low", "Close", "Volume"):
        source = by_lower.get(canonical.lower())
        if source is None and canonical == "Close":
            source = by_lower.get("adj close")
        if source is not None:
            rename[source] = canonical
    result = result.rename(columns=rename)
    result.index = pd.DatetimeIndex(pd.to_datetime(result.index))
    if result.index.tz is not None:
        result.index = result.index.tz_convert("America/New_York").tz_localize(None)
    result.index = result.index.normalize()
    return normalize_daily(result)


def _fetch_yfinance(config: dict, start: date, end_exclusive: date) -> pd.DataFrame:
    data = config["data"]
    provider = YFinanceProvider(data.get("timeout_seconds", 30))
    return provider.fetch_daily(config["symbol"], start, end_exclusive)


def _fetch_stooq(config: dict, start: date, end_inclusive: date) -> pd.DataFrame:
    data = config["data"]
    symbol = data.get("stooq_symbol", "{}.us".format(config["symbol"].lower()))
    response = requests.get(
        "https://stooq.com/q/d/l/",
        params={
            "s": symbol,
            "i": "d",
            "d1": start.strftime("%Y%m%d"),
            "d2": end_inclusive.strftime("%Y%m%d"),
        },
        timeout=int(data.get("timeout_seconds", 30)),
    )
    response.raise_for_status()
    if not response.text.strip() or "No data" in response.text:
        raise RuntimeError("Stooq returned no daily bars")
    if response.text.lstrip().lower().startswith(("<!doctype html", "<html")):
        raise RuntimeError("Stooq returned an HTML challenge page instead of CSV data")
    frame = pd.read_csv(StringIO(response.text), parse_dates=["Date"])
    if frame.empty:
        raise RuntimeError("Stooq returned an empty daily history")
    return _normalise_csv_frame(frame)


def _read_local_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError("Local fallback CSV does not exist: {}".format(path))
    return _normalise_csv_frame(pd.read_csv(path))


def _require_latest_row(frame: pd.DataFrame, expected: date, source: str) -> pd.DataFrame:
    if frame.empty:
        raise RuntimeError("{} returned no usable rows".format(source))
    frame = _normalise_csv_frame(frame)
    expected_ts = pd.Timestamp(expected)
    if expected_ts not in frame.index:
        last = frame.index[-1].date().isoformat()
        raise RuntimeError("{} ends at {}, expected latest completed session {}".format(source, last, expected))
    return frame.loc[frame.index <= expected_ts]


def fetch_history(
    config: dict,
    start: date,
    end: date,
    input_csv: str = None,
    now: datetime = None,
):
    """Fetch through the latest completed NYSE session: yfinance, Stooq, then CSV."""
    data = config["data"]
    expected = _latest_completed_session(config, end, now)
    if expected < start:
        raise RuntimeError("Latest completed session precedes the requested history start")
    end_exclusive = expected + timedelta(days=1)
    attempts = int(data.get("retry_count", 3))
    delay = int(data.get("retry_delay_seconds", 3))
    sources = [
        ("yfinance", lambda: _fetch_yfinance(config, start, end_exclusive)),
        ("Stooq", lambda: _fetch_stooq(config, start, expected)),
    ]
    errors = []
    for source, fetch in sources:
        try:
            frame = _retry_fetch(
                lambda: _require_latest_row(fetch(), expected, source),
                attempts,
                delay,
            )
            frame = frame.loc[frame.index >= pd.Timestamp(start)]
            LOGGER.info("Backtest source selected: %s; latest session: %s", source, expected)
            return frame, source, expected
        except Exception as exc:
            LOGGER.warning("Backtest source %s failed (%s)", source, type(exc).__name__)
            errors.append("{}: {}".format(source, exc))

    csv_path = Path(input_csv or data.get("backtest_csv_fallback", "data/MRNA.csv"))
    try:
        frame = _require_latest_row(_read_local_csv(csv_path), expected, "local CSV")
        frame = frame.loc[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(expected))]
        LOGGER.info("Backtest source selected: local CSV %s; latest session: %s", csv_path, expected)
        return frame, "local CSV ({})".format(csv_path), expected
    except Exception as exc:
        errors.append("local CSV: {}".format(exc))
    raise RuntimeError(
        "Could not retrieve MRNA history through latest completed session {}. "
        "Tried yfinance, Stooq, and local CSV in order. {}".format(expected, " | ".join(errors))
    )


def replay(frame: pd.DataFrame, config: dict, regime_enabled: bool = True):
    replay_config = deepcopy(config)
    replay_config.setdefault("regime_filter", {})["enabled"] = bool(regime_enabled)
    state = empty_state()
    events = []
    for index in range(len(frame)):
        alerts = process_close(frame, index, state, replay_config)
        row = frame.iloc[index]
        for event in alerts:
            if event.get("type") not in ("level1", "level2", "level3"):
                continue
            events.append({
                **event,
                "date": frame.index[index].date().isoformat(),
                "price": float(row["Close"]),
                "high": float(row["High"]),
                "distance60": _float(row.get("distance60")),
                "rsi14": _float(row.get("rsi14")),
                "volume_ratio": _float(row.get("volume_ratio")),
                "regime": regime_filter_status(row, replay_config)[1],
            })
    statuses = {
        (event.get("date"), tuple(event.get("signals", []))): event
        for event in state.get("level2_events", [])
    }
    return events, state, statuses


def _status_for_event(event: dict, statuses: dict) -> str:
    parent_signals = event.get("parent_signals", event.get("signals", []))
    record = statuses.get((event.get("date"), tuple(parent_signals)))
    if not record and event.get("type") == "level3":
        candidates = [
            value for value in statuses.values()
            if value.get("swing_id") == event.get("swing_id")
            and value.get("date", "") <= event.get("date", "")
        ]
        if candidates:
            record = sorted(candidates, key=lambda value: value.get("date", ""))[-1]
    if not record:
        return "—"
    status = record.get("status", "active")
    if status == "invalidated":
        return "失效（{}）".format(record.get("invalidated_date", ""))
    if status == "expired":
        return "未失效"
    return "观察中"


def _metric_for_event(frame: pd.DataFrame, event: dict, horizons, excursion_horizon: int) -> dict:
    try:
        index = int(frame.index.get_loc(pd.Timestamp(event["date"])))
    except (KeyError, TypeError, ValueError):
        return {**{int(days): None for days in horizons}, "followup_sessions": 0, "mae": None, "mfe": None}
    close = float(frame["Close"].iloc[index])
    available = min(int(excursion_horizon), max(0, len(frame) - index - 1))
    future_returns = {}
    for days in horizons:
        days = int(days)
        future_returns[days] = (
            (float(frame["Close"].iloc[index + days]) / close - 1.0) * 100.0
            if index + days < len(frame) else None
        )
    mae = mfe = None
    if available >= int(excursion_horizon):
        future = frame.iloc[index + 1:index + 1 + int(excursion_horizon)]
        lowest_position = int(future["Low"].to_numpy().argmin())
        max_before_low = float(future["High"].iloc[:lowest_position + 1].max())
        lowest_low = float(future["Low"].min())
        mae = max(0.0, (max_before_low / close - 1.0) * 100.0)
        mfe = max(0.0, (close - lowest_low) / close * 100.0)
    return {
        **future_returns,
        "followup_sessions": available,
        "mae": mae,
        "mfe": mfe,
    }


def _signal_rows(frame: pd.DataFrame, events: list, statuses: dict, horizons, excursion_horizon: int) -> list:
    rows = []
    for event in events:
        if event.get("type") not in ("level2", "level3"):
            continue
        metric = _metric_for_event(frame, event, horizons, excursion_horizon)
        for name in event.get("signals", []):
            rows.append({
                **event,
                "parent_signals": list(event.get("signals", [])),
                "signals": [name],
                "signal": name,
                "metrics": metric,
                "status_text": _status_for_event(event, statuses),
            })
    return sorted(rows, key=lambda row: (row["date"], row["level"], row["signal"]))


def _pct(value) -> str:
    return "N/A" if value is None else "{:+.2f}%".format(value)


def _signal_table(rows: list, horizons, include_status: bool = True) -> list:
    columns = ["级别", "信号", "日期", "信号收盘价"]
    columns += ["{}日收盘收益".format(days) for days in horizons]
    columns += ["MAE（60日）", "MFE（60日）", "完整后续日数"]
    if include_status:
        columns.append("二级失效状态")
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        values = ["L{}".format(row["level"]), row["signal"], row["date"], "USD {:.2f}".format(row["price"])]
        values += [_pct(row["metrics"].get(int(days))) for days in horizons]
        values += [
            _pct(row["metrics"].get("mae")),
            _pct(row["metrics"].get("mfe")),
            str(row["metrics"].get("followup_sessions", 0)),
        ]
        if include_status:
            values.append(row["status_text"])
        lines.append("| " + " | ".join(values) + " |")
    if not rows:
        lines.append("| " + " | ".join(["无"] + ["—"] * (len(columns) - 1)) + " |")
    return lines


def _performance_summary(rows: list) -> list:
    lines = [
        "| 级别 | 信号代码数 | 完整60日样本 | 胜率 | MAE中位数 | MFE中位数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for level in (2, 3):
        subset = [row for row in rows if row["level"] == level]
        complete = [row for row in subset if row["metrics"].get(60) is not None]
        wins = sum(1 for row in complete if row["metrics"][60] < 0)
        win_rate = "{:.1%}".format(wins / len(complete)) if complete else "N/A"
        maes = [row["metrics"]["mae"] for row in complete if row["metrics"].get("mae") is not None]
        mfes = [row["metrics"]["mfe"] for row in complete if row["metrics"].get("mfe") is not None]
        mae_median = "{:.2f}%".format(float(pd.Series(maes).median())) if maes else "N/A"
        mfe_median = "{:.2f}%".format(float(pd.Series(mfes).median())) if mfes else "N/A"
        lines.append("| L{} | {} | {} | {} | {} | {} |".format(
            level, len(subset), len(complete), win_rate, mae_median, mfe_median
        ))
    return lines


def _period_specs(config: dict, latest: date) -> list:
    configured = config.get("backtest", {}).get("periods", [])
    periods = []
    for item in configured:
        start = date.fromisoformat(str(item["start"]))
        end_value = item.get("end", "latest")
        end = latest if str(end_value).lower() == "latest" else min(date.fromisoformat(str(end_value)), latest)
        periods.append({"name": item["name"], "start": start, "end": end})
    return periods


def _events_in_period(events: list, start: date, end: date) -> list:
    if end < start:
        return []
    return [event for event in events if start.isoformat() <= event.get("date", "") <= end.isoformat()]


def _code_count(events: list, event_type: str) -> int:
    return sum(len(event.get("signals", [])) for event in events if event.get("type") == event_type)


def _failure_stats(events: list, statuses: dict):
    level2 = [event for event in events if event.get("type") == "level2"]
    invalidated = sum(1 for event in level2 if _status_for_event(event, statuses).startswith("失效"))
    matured = sum(1 for event in level2 if _status_for_event(event, statuses) in ("未失效",) or _status_for_event(event, statuses).startswith("失效"))
    active = len(level2) - matured
    rate = "{:.1%} ({}/{})".format(invalidated / matured, invalidated, matured) if matured else "N/A"
    return rate, active


def _average_peak_offset(frame: pd.DataFrame, events: list, start: date, end: date) -> str:
    period_frame = frame.loc[(frame.index.date >= start) & (frame.index.date <= end)]
    if period_frame.empty:
        return "N/A"
    peak_index = int(frame.index.get_loc(period_frame["High"].idxmax()))
    offsets = []
    for event in events:
        if event.get("type") != "level2":
            continue
        try:
            signal_index = int(frame.index.get_loc(pd.Timestamp(event["date"])))
        except KeyError:
            continue
        offsets.append(signal_index - peak_index)
    return "{:+.1f}".format(sum(offsets) / len(offsets)) if offsets else "N/A"


def _comparison_table(frame, raw_events, raw_statuses, filtered_events, filtered_statuses, periods):
    lines = [
        "| 区间 | 过滤 | L1/O代码 | L2/T代码 | L3/C代码 | L2失效率 | 未满失效窗 | L2距区间最高点均值（交易日） |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for period in periods:
        start, end = period["start"], period["end"]
        raw = _events_in_period(raw_events, start, end)
        filtered = _events_in_period(filtered_events, start, end)
        for label, events, statuses in (
            ("未过滤", raw, raw_statuses),
            ("regime过滤", filtered, filtered_statuses),
        ):
            failure, active = _failure_stats(events, statuses)
            offset = _average_peak_offset(frame, events, start, end)
            lines.append("| {} ({} 至 {}) | {} | {} | {} | {} | {} | {} | {} |".format(
                period["name"], start, end, label,
                _code_count(events, "level1"), _code_count(events, "level2"), _code_count(events, "level3"),
                failure, active, offset,
            ))
    return lines


def _draw_candles(frame: pd.DataFrame, events: list, suppressed: list, path: Path, start: date, end: date):
    plot = frame.loc[(frame.index.date >= start) & (frame.index.date <= end)]
    if plot.empty:
        return
    fig, ax = plt.subplots(figsize=(19, 8))
    x_values = mdates.date2num(plot.index.to_pydatetime())
    width = 0.62
    for x, (_, row) in zip(x_values, plot.iterrows()):
        rising = row["Close"] >= row["Open"]
        color = "#d9534f" if rising else "#2e8b57"
        ax.vlines(x, row["Low"], row["High"], color=color, linewidth=0.7)
        bottom = min(row["Open"], row["Close"])
        height = max(abs(row["Close"] - row["Open"]), 0.02)
        ax.add_patch(Rectangle((x - width / 2, bottom), width, height, facecolor=color, edgecolor=color, linewidth=0.5))
    styles = {"level2": ("^", "#ff7f0e", "Filtered L2"), "level3": ("v", "#1f77b4", "Filtered L3")}
    for kind, (marker, color, label) in styles.items():
        subset = [event for event in events if event.get("type") == kind and start.isoformat() <= event["date"] <= end.isoformat()]
        if subset:
            ax.scatter(
                pd.to_datetime([event["date"] for event in subset]),
                [event["price"] for event in subset],
                marker=marker, color=color, s=55, label=label, zorder=5,
            )
    suppressed_keys = set()
    filtered_keys = {
        (event.get("date"), event.get("type"), tuple(event.get("signals", [])))
        for event in events
    }
    for event in suppressed:
        key = (event.get("date"), event.get("type"), tuple(event.get("signals", [])))
        if key in filtered_keys or key in suppressed_keys:
            continue
        if event.get("type") not in ("level2", "level3") or not (start.isoformat() <= event["date"] <= end.isoformat()):
            continue
        suppressed_keys.add(key)
        ax.scatter(pd.Timestamp(event["date"]), event["price"], marker="x", color="#777777", s=46, alpha=0.65, zorder=4)
    if suppressed_keys:
        ax.scatter([], [], marker="x", color="#777777", label="Suppressed by regime")
    ax.set_title("MRNA daily candles: effective signals and regime-suppressed candidates")
    ax.set_ylabel("USD")
    ax.grid(True, alpha=0.2)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3 if (end - start).days > 900 else 1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _focus_case(frame, raw_events, filtered_events, config, month: str, reference_price: float) -> str:
    month_start = pd.Timestamp(month + "-01")
    target = month_start + pd.Timedelta(days=14)
    candidates = [
        event for event in raw_events
        if event.get("type") == "level3"
        and abs((pd.Timestamp(event["date"]) - target).days) <= 45
        and abs(float(event["price"]) / reference_price - 1.0) <= 0.25
    ]
    if not candidates:
        return "- {}（约 USD {:.0f}）：目标日期前后 45 天内没有价格在参考值 ±25% 的未过滤 L3 事件。".format(month, reference_price)
    event = sorted(candidates, key=lambda item: (
        abs(float(item["price"]) / reference_price - 1.0),
        abs((pd.Timestamp(item["date"]) - target).days),
    ))[0]
    row = frame.loc[pd.Timestamp(event["date"])]
    passes, metrics = regime_filter_status(row, config)
    matching = [
        item for item in filtered_events
        if item.get("type") == "level3"
        and item.get("date") == event.get("date")
        and set(item.get("signals", [])).intersection(event.get("signals", []))
    ]
    if matching:
        outcome = "过滤后仍触发"
    elif not passes:
        outcome = "regime未通过，过滤后不触发且只记抑制日志"
    else:
        outcome = "regime通过，但过滤回放的前置状态或去重条件不成立，未触发L3"
    codes = ", ".join(event.get("signals", []))
    rules = "; ".join("{}: {}".format(code, SIGNAL_FORMULAS.get(code, "公式见 config.yaml")) for code in event.get("signals", []))
    premium = _float(metrics.get("sma50_premium"))
    return60 = _float(metrics.get("return60"))
    distance = _float(metrics.get("distance_from_52w_high"))
    return (
        "- {}（参考约 USD {:.0f}）：附近未过滤 L3 为 {}，收盘 USD {:.2f}，信号 {}。触发公式：{}。"
        "regime核验：收盘/SMA50溢价 {}，60日涨幅 {}，距252交易日最高价 {}；增长门槛 {}，高位门槛 {}；{}。"
    ).format(
        month, reference_price, event["date"], event["price"], codes, rules,
        _pct(premium * 100 if premium is not None else None),
        _pct(return60 * 100 if return60 is not None else None),
        _pct(distance * 100 if distance is not None else None),
        "通过" if metrics.get("growth_ok") else "未通过",
        "通过" if metrics.get("near_52w_high") else "未通过",
        outcome,
    )


def _recent_signal_rows(rows: list, start: date, end: date) -> list:
    return [row for row in rows if start.isoformat() <= row["date"] <= end.isoformat()]


def create_report(
    frame: pd.DataFrame,
    config: dict,
    output_path: str,
    chart_path: str,
    source_note: str = "yfinance",
    expected_latest: date = None,
):
    if frame.empty:
        raise ValueError("Cannot create a report from an empty history")
    latest_date = frame.index[-1].date()
    if expected_latest and latest_date != expected_latest:
        raise RuntimeError("Report data ends at {}, expected latest session {}".format(latest_date, expected_latest))
    periods = _period_specs(config, latest_date)
    evaluation_start = min((period["start"] for period in periods), default=date(2020, 1, 1))
    evaluation_frame = frame.loc[frame.index >= pd.Timestamp(evaluation_start)]
    if evaluation_frame.empty:
        raise ValueError("History does not include the configured evaluation periods")
    raw_events, raw_state, raw_statuses = replay(evaluation_frame, config, regime_enabled=False)
    filtered_events, filtered_state, filtered_statuses = replay(evaluation_frame, config, regime_enabled=True)
    horizons = [int(value) for value in config.get("backtest", {}).get("forward_return_sessions", [5, 10, 20, 60])]
    excursion_horizon = int(config.get("backtest", {}).get("excursion_horizon_sessions", 60))
    signal_rows = _signal_rows(frame, filtered_events, filtered_statuses, horizons, excursion_horizon)
    raw_rows = _signal_rows(frame, raw_events, raw_statuses, horizons, excursion_horizon)
    l3_rows = [row for row in signal_rows if row["level"] == 3]

    peak_window = frame.loc[(frame.index >= "2021-08-01") & (frame.index <= "2021-08-31")]
    if peak_window.empty:
        peak_date, peak_high = "N/A", None
    else:
        peak_date = peak_window["High"].idxmax().date().isoformat()
        peak_high = float(peak_window["High"].max())
    historical_start, historical_end = date(2020, 1, 1), date(2022, 6, 30)
    historical_l2 = _events_in_period(
        [event for event in filtered_events if event.get("type") == "level2"],
        historical_start, min(historical_end, latest_date),
    )
    first_valid = next(
        (event for event in historical_l2
         if event["date"] >= peak_date and _status_for_event(event, filtered_statuses) == "未失效"),
        None,
    ) if peak_high is not None else None
    if first_valid and peak_high is not None:
        peak_pos = int(frame.index.get_loc(pd.Timestamp(peak_date)))
        signal_pos = int(frame.index.get_loc(pd.Timestamp(first_valid["date"])))
        delta_sessions = signal_pos - peak_pos
        delta_calendar = (pd.Timestamp(first_valid["date"]) - pd.Timestamp(peak_date)).days
        delta_price = first_valid["price"] - peak_high
        peak_comparison = (
            "2021年8月峰值之后首个未失效 L2 为 {}（USD {:.2f}），峰值为 {}（USD {:.2f}）；"
            "相差 {} 个交易日、{} 个日历日，信号收盘相对峰值最高价差 USD {:+.2f}（{:+.1%}）。"
        ).format(
            first_valid["date"], first_valid["price"], peak_date, peak_high,
            delta_sessions, delta_calendar, delta_price, delta_price / peak_high,
        )
    else:
        peak_comparison = "没有找到峰值之后已走完 10 个交易日且未失效的 L2，或 2021 年 8 月峰值数据不完整。"

    comparison = _comparison_table(
        frame, raw_events, raw_statuses, filtered_events, filtered_statuses, periods
    )
    suppression_count = sum(
        1 for item in filtered_state.get("signal_log", [])
        if item.get("status") == "suppressed_by_regime"
    )
    recent_start = latest_date - timedelta(days=365)
    recent_rows = _recent_signal_rows(signal_rows, recent_start, latest_date)
    recent_l3_rows = [row for row in recent_rows if row["level"] == 3]
    filtered_keys = {
        (event.get("date"), event.get("type"), tuple(event.get("signals", [])))
        for event in filtered_events
    }
    suppressed_events = [
        event for event in raw_events
        if (event.get("date"), event.get("type"), tuple(event.get("signals", []))) not in filtered_keys
    ]
    _draw_candles(
        frame, filtered_events, suppressed_events, Path(chart_path),
        date(2020, 1, 1), latest_date,
    )

    lines = [
        "# MRNA 见顶信号回测报告",
        "",
        "- 行情范围：{} 至 {}，共 {} 个交易日；最新目标交易日：{}。".format(
            frame.index[0].date(), latest_date, len(frame), expected_latest or latest_date
        ),
        "- 来源：{}；回测下载顺序为 yfinance → Stooq → 本地 CSV。".format(source_note),
        "- 52周高点使用 252 个交易日内最高价；最新信号仅统计截至最新完整收盘日。",
        "- Regime 生效条件：收盘价较 SMA50 高至少 {:.0%} 或 60 日涨幅至少 {:.0%}，并且收盘价距滚动 252 日最高价不超过 {:.0%}。".format(
            float(config.get("regime_filter", {}).get("min_sma50_premium", 0.30)),
            float(config.get("regime_filter", {}).get("min_return", 0.80)),
            float(config.get("regime_filter", {}).get("max_distance_from_52w_high", 0.15)),
        ),
        "- 不满足 regime 的 O/T/C 原始命中只写入 signal_log，标记 suppressed_by_regime，不推进等级、不通知；本次回测发现 {} 个被抑制的信号命中。".format(suppression_count),
        "- 未来 N 日收益 = 第 N 个后续交易日收盘价 / 信号收盘价 - 1；不足 N 日时为 N/A。",
        "- 胜率定义为完整 60 个后续交易日的收盘收益 < 0；未走完 60 日的信号不进入胜率或 MAE/MFE 中位数。",
        "- 对 L2/L3 看跌信号，MAE = 信号后 60 日内最低价出现之前（含最低价当天）最高价相对信号收盘的最大上行；MFE = 60 日内最低价相对信号收盘的最大下跌幅。",
        "- 二级失效：信号后 10 个交易日内收盘价高于信号日最高价。失效率只用已失效或已经走完观察期的 L2；仍在观察期内单列。",
        "- 区间提前/滞后 = L2 日期序号 - 该区间最高日序号；负数为早于区间最高点，正数为晚于最高点。",
        "",
        "## 分段统计：regime 过滤前后",
        "",
    ]
    lines += comparison
    lines += [
        "",
        "## 分段总体说明",
        "",
        "- 2020-01 至 2022-06：{}".format(peak_comparison),
        "- 所有区间按日期连续回放；首次状态从 2020-01-01 初始化，指标使用之前的历史数据热身。",
        "",
        "## 按等级汇总（regime过滤后）",
        "",
    ]
    lines += _performance_summary(signal_rows)
    lines += [
        "",
        "## 每一个 L2/L3 信号的收益与波动",
        "",
        "MAE/MFE 按信号后完整 60 个交易日计算；最新尚不足 60 日的行保留已具备的收益，波动值为 N/A。",
        "",
    ]
    lines += _signal_table(signal_rows, horizons)
    lines += [
        "",
        "## 全部三级信号及之后 60 日走势（regime过滤后）",
        "",
    ]
    lines += _signal_table(l3_rows, horizons)
    lines += ["", "## 未过滤信号的复查", "", "### 按等级汇总", ""]
    lines += _performance_summary(raw_rows)
    for level in (3, 2):
        lines += ["", f"### 全部未过滤 L{level} 及后续收益", ""]
        lines += _signal_table([row for row in raw_rows if row["level"] == level], horizons)
    lines += [
        "",
        "## 2021-01 与 2024-02 附近的 L3 复查",
        "",
        "按未过滤 L3 中距目标月份中心 45 日以内、且收盘价在参考价 ±25% 的事件选取最接近参考价者；公式以信号代码对应规则为准。",
        "",
        _focus_case(frame, raw_events, filtered_events, config, "2021-01", 105.0),
        "",
        _focus_case(frame, raw_events, filtered_events, config, "2024-02", 100.0),
        "",
        "## 最近 12 个月（regime过滤后）",
        "",
        "窗口：{} 至 {}。".format(recent_start, latest_date),
        "",
    ]
    lines += _signal_table(recent_rows, horizons)
    lines += [
        "",
        "## 图表",
        "",
        "![MRNA 日线 K 线、有效信号及 regime 抑制候选]({})".format(Path(chart_path).name),
        "",
        "橙色上三角为有效 L2，蓝色下三角为有效 L3，灰色叉号为未通过 regime 的原始候选。",
        "",
        "## 解释边界",
        "",
        "所有指标均按逐日可得数据回放；结果不含滑点、佣金、盘中成交差异或期权损益。信号统计是历史规则评估，不代表未来表现。",
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "latest_session": latest_date.isoformat(),
        "raw_level2_events": sum(1 for event in raw_events if event.get("type") == "level2"),
        "filtered_level2_events": sum(1 for event in filtered_events if event.get("type") == "level2"),
        "filtered_level3_events": sum(1 for event in filtered_events if event.get("type") == "level3"),
        "suppressed_signal_hits": suppression_count,
        "peak_date": peak_date,
        "peak_high": peak_high,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay MRNA signals and write a Markdown report")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output")
    parser.add_argument("--chart")
    parser.add_argument("--start", default=None, help="History start, including indicator warm-up; defaults to config")
    parser.add_argument("--end", default=None, help="Inclusive target end date; defaults to the latest completed session")
    parser.add_argument("--input-csv", default=None, help="Local OHLCV CSV fallback, attempted after yfinance and Stooq")
    parser.add_argument("--source-note", default=None, help="Override the source note in the report")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    timezone = ZoneInfo(config.get("market", {}).get("timezone", "America/New_York"))
    today = datetime.now(timezone).date()
    end = date.fromisoformat(args.end) if args.end else today
    start = date.fromisoformat(args.start) if args.start else date.fromisoformat(
        config.get("backtest", {}).get("warmup_start", "2018-10-01")
    )
    frame, source_note, expected = fetch_history(config, start, end, args.input_csv)
    if args.source_note:
        source_note = args.source_note
    frame = frame.loc[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(expected))]
    if frame.empty:
        raise RuntimeError("No history remains after applying the requested date range")
    frame = add_indicators(frame, config)
    schedule = _market_schedule(config, frame.index[0].date(), frame.index[-1].date() + timedelta(days=7))
    frame = mark_weekly_final_sessions(frame, schedule)
    output = args.output or config["reports"]["backtest_markdown"]
    chart = args.chart or config["reports"]["backtest_chart"]
    summary = create_report(frame, config, output, chart, source_note, expected)
    print("Report: {}".format(output))
    print("Chart: {}".format(chart))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
