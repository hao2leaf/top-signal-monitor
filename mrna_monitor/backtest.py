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

from .call_addon_report import write_call_addon_study
from .config import load_config
from .indicators import add_indicators, mark_weekly_final_sessions
from .path_options import add_path_features
from .path_report import make_path_report
from .provider import YFinanceProvider, normalize_daily
from .runtime import _market_schedule, _retry_fetch
from .short_calls import write_short_call_study
from .short_puts import write_short_put_study
from .signals import regime_filter_status
from .state import empty_state, process_close
from .study_report import fmt, table, write_study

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
    "T4": "ARMED，距 60 日高点 < 10%、单日跌 ≥ 7%、量比 ≥ 2",
    "T5": "低开 ≥ 2% 后收盘跌破前低",
    "T6": "创 20 日新高并突破最近已确认且在 60 日内的波段高点，RSI 较该点低 ≥ 5",
    "T7": "当日最高价突破前一已确认波段高点，收盘低于该高点的 98%",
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


def _latest_completed_session(config: dict, target_end: date, now: datetime | None = None) -> date:
    timezone = ZoneInfo(config.get("market", {}).get("timezone", "America/New_York"))
    local_now = now or datetime.now(timezone)
    if local_now.tzinfo is None:
        local_now = local_now.replace(tzinfo=timezone)
    else:
        local_now = local_now.astimezone(timezone)
    target = min(target_end, local_now.date())
    schedule = _market_schedule(config, target - timedelta(days=30), target)
    if schedule.empty:
        raise RuntimeError(f"No NYSE sessions found on or before {target.isoformat()}")
    now_utc = pd.Timestamp(local_now).tz_convert("UTC")
    completed = schedule.loc[schedule["market_close"] <= now_utc]
    if completed.empty:
        raise RuntimeError(f"No completed NYSE session found on or before {target.isoformat()}")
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
        raise FileNotFoundError(f"Local fallback CSV does not exist: {path}")
    return _normalise_csv_frame(pd.read_csv(path))


def _require_latest_row(frame: pd.DataFrame, expected: date, source: str) -> pd.DataFrame:
    if frame.empty:
        raise RuntimeError(f"{source} returned no usable rows")
    frame = _normalise_csv_frame(frame)
    expected_ts = pd.Timestamp(expected)
    if expected_ts not in frame.index:
        last = frame.index[-1].date().isoformat()
        raise RuntimeError(f"{source} ends at {last}, expected latest completed session {expected}")
    return frame.loc[frame.index <= expected_ts]


def fetch_history(
    config: dict,
    start: date,
    end: date,
    input_csv: str | None = None,
    now: datetime | None = None,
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
                lambda fetch=fetch, source=source: _require_latest_row(fetch(), expected, source),
                attempts,
                delay,
            )
            frame = frame.loc[frame.index >= pd.Timestamp(start)]
            LOGGER.info("Backtest source selected: %s; latest session: %s", source, expected)
            return frame, source, expected
        except RuntimeError as exc:
            LOGGER.warning("Backtest source %s failed (%s)", source, type(exc).__name__)
            errors.append(f"{source}: {exc}")

    csv_path = Path(input_csv or data.get("backtest_csv_fallback", "data/MRNA.csv"))
    try:
        frame = _require_latest_row(_read_local_csv(csv_path), expected, "local CSV")
        frame = frame.loc[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(expected))]
        LOGGER.info("Backtest source selected: local CSV %s; latest session: %s", csv_path, expected)
        return frame, f"local CSV ({csv_path})", expected
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        errors.append(f"local CSV: {exc}")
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
        alerts = process_close(frame, index, state, replay_config, filter_l2_for_backtest=regime_enabled)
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
    audits = {}
    for item in state.get("signal_log", []):
        if item.get("level") == 1 and item["status"] == "triggered":
            audits.setdefault(item["date"], []).append(item["signal"])
    if replay_config["regime_filter"].get("scope") == "l2_notifications":
        events.extend({"level": 1, "type": "level1", "date": d, "signals": names} for d, names in audits.items())
        events.sort(key=lambda event: (event["date"], event["level"]))
    statuses = {
        (event.get("date"), tuple(event.get("signals", []))): event
        for event in state.get("published_l2", state.get("level2_events", []))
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
            record = max(reversed(candidates), key=lambda value: value.get("date", ""))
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
    rate = f"{invalidated / matured:.1%} ({invalidated}/{matured})" if matured else "N/A"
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
    return f"{sum(offsets) / len(offsets):+.1f}" if offsets else "N/A"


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
    styles = {"level2": ("^", "#ff7f0e", "L2 bearish watch"), "level3": ("v", "#1f77b4", "L3 rebound watch")}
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


def create_report(
    frame: pd.DataFrame,
    config: dict,
    output_path: str,
    chart_path: str,
    source_note: str = "yfinance",
    expected_latest: date | None = None,
):
    if frame.empty:
        raise ValueError("Cannot create a report from an empty history")
    latest_date = frame.index[-1].date()
    if expected_latest and latest_date != expected_latest:
        raise RuntimeError(f"Report data ends at {latest_date}, expected latest session {expected_latest}")
    config = deepcopy(config)
    config["path_study"]["historical"] = True
    frame = add_path_features(frame, config)
    periods = _period_specs(config, latest_date)
    evaluation_start = min((period["start"] for period in periods), default=date(2020, 1, 1))
    evaluation_frame = frame.loc[frame.index >= pd.Timestamp(evaluation_start)]
    if evaluation_frame.empty:
        raise ValueError("History does not include the configured evaluation periods")
    raw_events, _, raw_statuses = replay(evaluation_frame, config, regime_enabled=False)
    filtered_events, filtered_state, filtered_statuses = replay(evaluation_frame, config, regime_enabled=True)
    other_config = deepcopy(config)
    slope = config["path_study"]["require_positive_slope"]
    other_config["path_study"]["require_positive_slope"] = not slope
    other_events, _, _ = replay(evaluation_frame, other_config)
    variants = {"L2": filtered_events, "L3_slope_off": other_events if slope else filtered_events,
                "L3_slope_on": filtered_events if slope else other_events}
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
        peak_comparison = ("该回放区间没有 2021 年 8 月行情。" if peak_high is None else
                           f"2021 年 8 月峰值为 {peak_date}（USD {peak_high:.2f}）。从峰值日至 "
                           f"{min(historical_end, latest_date)}，已完成失效观察且仍有效的 L2 为 0 次。")

    comparison = _comparison_table(
        frame, raw_events, raw_statuses, filtered_events, filtered_statuses, periods
    )
    suppression_count = sum(
        1 for item in filtered_state.get("signal_log", [])
        if item.get("status") == "suppressed_by_regime"
    )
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

    lines = make_path_report(frame, variants, config, Path(output_path).parent)
    write_short_put_study(frame, raw_events, config, Path(output_path).parent, source_note)
    write_short_call_study(frame, raw_events, config, Path(output_path).parent, source_note)
    write_call_addon_study(frame, raw_events, config, Path(output_path).parent, source_note)
    lines += ["## 短期期权与信号图", "",
              "[L3 按时间补仓与逐笔成交](l3_timed_calls.md)", "",
              "[原 L3 跌破半价补仓对照](l3_cluster_calls.md)", "",
              "[L3 不补仓 · 到期日开盘平仓与卖后高点](l3_open_exits.md)", "",
              "[L3 次日开盘平仓与延期补仓](l3_call_addon.md)", "",
              "[L3 三周期看涨期权逐笔回测](l3_three_week_calls.md)", "",
              "[短期期权逐笔回测](l2_two_week_puts.md) · [可缩放的全部信号 K 线](mrna_signals.html) · [近期放大图](l2_recent.png)", ""]
    lines += write_study(frame, filtered_events, config)
    lines += ["## 各段实际使用的日线来源", ""]
    coverage = []
    for period in periods:
        sample = frame.loc[str(period["start"]):str(period["end"])]
        coverage.append([period["name"], sample.index.min().date() if len(sample) else "—",
                         sample.index.max().date() if len(sample) else "—", len(sample),
                         source_note if len(sample) else "无数据"])
    lines += table(["区间", "实际首日", "实际末日", "交易日数", "实际来源"], coverage)
    lines += [f"行情热身自 {frame.index[0].date()}，最新完成交易日 {latest_date}。", "",
              "## 分段过滤对照（未分簇）", "",
              "L1 为内部 ARMED 记录。两次回放只切换 L2 推送过滤，L3 使用相同内部前提和回撤门槛。", ""]
    lines += comparison
    lines += ["", peak_comparison, "", "## 逐日事件明细（未分簇）", "",
              "日期、代码与正股远期收益供核查。各等级的方向性收益、MAE/MFE 与期权结果以簇首明细为准。", ""]
    horizons = config["backtest"]["forward_return_sessions"]
    for level in (2, 3):
        details = []
        for event in filtered_events:
            if event["level"] != level:
                continue
            outcome = _metric_for_event(frame, event, horizons, 60)
            details.append([event["date"], ",".join(event["signals"]), fmt(event["price"]),
                            *[fmt(outcome[n] / 100, True) if outcome[n] is not None else "—" for n in horizons],
                            _status_for_event(event, filtered_statuses) if level == 2 else "—"])
        lines += [f"### L{level}", ""]
        lines += table(["日期", "代码", "收盘价", *[f"{n}日标的收益" for n in horizons], "L2失效状态"], details)
    lines += ["## 最近 12 个月的观察事件", ""]
    recent = _events_in_period(filtered_events, latest_date - timedelta(days=365), latest_date)
    lines += table(["日期", "等级", "代码", "收盘价"],
                   [[e["date"], f"L{e['level']}", ",".join(e["signals"]), fmt(e["price"])]
                    for e in recent if e["level"] in (2, 3)])
    lines += ["## 历史 L3 复查", ""]
    for month, target in [("2021-01", 105), ("2024-02", 100)]:
        day = pd.Timestamp(month + "-15")
        candidates = [e for e in filtered_events if e["level"] == 3 and
                      abs((pd.Timestamp(e["date"]) - day).days) <= 45 and abs(e["price"] / target - 1) <= .25]
        if not candidates:
            lines += [f"- {month}（约 USD {target}）：前后 45 天、参考价 ±25% 内没有符合新版条件的 L3。"]
            continue
        e = min(candidates, key=lambda e: abs(e["price"] - target))
        rules = "、".join(SIGNAL_FORMULAS[c] for c in e["signals"])
        lines += [(f"- {month}（约 USD {target}）：邻近事件 {e['date']}，USD {e['price']:.2f}。"
                  f"内部已有 L2，离 60 日高点 {e['distance60']:.1%}，触发 {rules}。")]
    lines += ["", "## K 线与观察点", "", f"![MRNA 日线]({Path(chart_path).name})", ""]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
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
    option_studies = parser.add_mutually_exclusive_group()
    option_studies.add_argument("--l3-cluster-only", action="store_true", help="Replay time-based L3 adds and the previous drawdown strategy")
    option_studies.add_argument("--l3-open-only", action="store_true", help="Only replay open-only L3 calls and their post-exit highs")
    option_studies.add_argument("--call-addon-only", action="store_true", help="Only replay next-open exits and the additional L3 call")
    option_studies.add_argument("--short-calls-only", action="store_true", help="Only run the three-week L3 call study")
    option_studies.add_argument("--short-puts-only", action="store_true", help="Only generate the two-week put study and zoomable charts")
    parser.add_argument("--snapshot", help="Use this historical daily CSV directly and require coverage through --end")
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
    if args.snapshot:
        expected = _latest_completed_session(config, end)
        path = Path(args.snapshot)
        frame = _require_latest_row(_read_local_csv(path), expected, str(path))
        source_note = f"本地日线快照 {path.as_posix()}"
    else:
        frame, source_note, expected = fetch_history(config, start, end, args.input_csv)
    if args.source_note:
        source_note += f"（备注：{args.source_note}）"
    frame = frame.loc[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(expected))]
    if frame.empty:
        raise RuntimeError("No history remains after applying the requested date range")
    frame = add_indicators(frame, config)
    schedule = _market_schedule(config, frame.index[0].date(), frame.index[-1].date() + timedelta(days=7))
    frame = mark_weekly_final_sessions(frame, schedule)
    output = args.output or config["reports"]["backtest_markdown"]
    chart = args.chart or config["reports"]["backtest_chart"]
    if args.short_puts_only or args.short_calls_only or args.call_addon_only or args.l3_open_only or args.l3_cluster_only:
        config["path_study"]["historical"] = True
        enriched = add_path_features(frame, config)
        first = min(period["start"] for period in config["backtest"]["periods"])
        events, _, _ = replay(enriched.loc[first:], config, regime_enabled=False)
        if args.call_addon_only or args.l3_open_only or args.l3_cluster_only:
            path = write_call_addon_study(enriched, events, config, Path(output).parent, source_note,
                                          open_only=args.l3_open_only, cluster_only=args.l3_cluster_only)
        elif args.short_calls_only:
            path = write_short_call_study(enriched, events, config, Path(output).parent, source_note)
        else:
            path = write_short_put_study(enriched, events, config, Path(output).parent, source_note, args.chart)
        print(path)
        return 0
    summary = create_report(frame, config, output, chart, source_note, expected)
    print(f"Report: {output}")
    print(f"Chart: {chart}")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
