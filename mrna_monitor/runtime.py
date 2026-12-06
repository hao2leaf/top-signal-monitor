import logging
import time
from datetime import date, datetime, timedelta
from typing import Optional, Tuple
try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - compatibility for older local runtimes
    from pytz import timezone as ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

from .indicators import add_indicators, mark_weekly_final_sessions
from .notifier import NotificationDispatcher
from .provider import create_provider
from .signals import evaluate_conditions, regime_filter_status
from .state import load_state, log_suppressed_signals, process_close, save_state


LOGGER = logging.getLogger(__name__)


def _parse_clock(value: str) -> Tuple[int, int]:
    hour, minute = value.split(":", 1)
    return int(hour), int(minute)


def resolve_scheduled_mode(now: datetime, config: dict) -> Optional[str]:
    """Return intraday/close inside configured local-time windows, otherwise None."""
    local_now = now.astimezone(ZoneInfo(config["market"].get("timezone", "America/New_York")))
    clock = local_now.hour * 60 + local_now.minute
    schedule = config.get("schedule", {})
    for mode, start_key, end_key in (
        ("intraday", "intraday_window_start", "intraday_window_end"),
        ("close", "close_window_start", "close_window_end"),
    ):
        start = _parse_clock(schedule[start_key])
        end = _parse_clock(schedule[end_key])
        if start[0] * 60 + start[1] <= clock <= end[0] * 60 + end[1]:
            return mode
    return None


def _market_schedule(config: dict, start: date, end: date) -> pd.DataFrame:
    calendar = mcal.get_calendar(config["market"].get("calendar", "NYSE"))
    return calendar.schedule(start_date=start.isoformat(), end_date=end.isoformat())


def is_market_session(config: dict, session_date: date) -> bool:
    return not _market_schedule(config, session_date, session_date).empty


def _retry_fetch(fetch, retry_count: int, delay_seconds: int):
    last_error = None
    for attempt in range(1, retry_count + 1):
        try:
            result = fetch()
            if result is None or getattr(result, "empty", False):
                raise RuntimeError("provider returned no data")
            return result
        except Exception as exc:
            last_error = exc
            LOGGER.warning("Data fetch attempt %s/%s failed (%s)", attempt, retry_count, type(exc).__name__)
            if attempt < retry_count:
                time.sleep(delay_seconds)
    raise RuntimeError("Market data failed after {} attempts: {}".format(retry_count, last_error))


def _fetch_frame(config: dict, mode: str, today: date) -> pd.DataFrame:
    data_cfg = config["data"]
    provider = create_provider(config)
    start = today - timedelta(days=int(data_cfg.get("history_years", 2)) * 365 + int(data_cfg.get("warmup_days", 120)))
    end = today + timedelta(days=1)
    frame = _retry_fetch(
        lambda: provider.fetch_daily(config["symbol"], start, end),
        int(data_cfg.get("retry_count", 3)),
        int(data_cfg.get("retry_delay_seconds", 3)),
    )
    frame = frame.loc[frame.index >= pd.Timestamp(start)]
    min_sessions = int(data_cfg.get("history_years", 2)) * 230
    if len(frame) < min_sessions:
        raise RuntimeError("Only {} daily rows received; at least {} are required".format(len(frame), min_sessions))
    if mode == "intraday":
        partial = _retry_fetch(
            lambda: provider.fetch_intraday(config["symbol"], today),
            int(data_cfg.get("retry_count", 3)),
            int(data_cfg.get("retry_delay_seconds", 3)),
        )
        partial.name = pd.Timestamp(today)
        frame = frame.loc[frame.index != pd.Timestamp(today)]
        frame = pd.concat([frame, partial.to_frame().T]).sort_index()
    elif frame.index[-1].date() != today:
        raise RuntimeError("No completed daily candle for {}".format(today.isoformat()))
    return frame


def _metrics_text(row: pd.Series) -> str:
    def ratio(close_key: str, sma_key: str) -> str:
        close, average = row.get(close_key), row.get(sma_key)
        try:
            close, average = float(close), float(average)
            return "{:+.1%}".format(close / average - 1) if average else "N/A"
        except (TypeError, ValueError):
            return "N/A"

    distance = row.get("distance60")
    try:
        distance_text = "{:.1%}".format(float(distance))
    except (TypeError, ValueError):
        distance_text = "N/A"
    try:
        volume_ratio = "{:.2f}x".format(float(row.get("volume_ratio")))
    except (TypeError, ValueError):
        volume_ratio = "N/A"
    try:
        rsi_text = "{:.1f}/{:.1f}".format(float(row.get("rsi14")), float(row.get("rsi14_week")))
    except (TypeError, ValueError):
        rsi_text = "N/A"
    close = float(row["Close"])
    return (
        "价格: ${:.2f}; 离60日高点: {}; 日/周RSI: {}; 量比: {}\n"
        "相对SMA10/20/50: {}/{}/{}"
    ).format(
        close, distance_text, rsi_text, volume_ratio,
        ratio("Close", "sma10"), ratio("Close", "sma20"), ratio("Close", "sma50"),
    )


def _alert_body(event: dict, row: pd.Series, config: dict, tag: str = "") -> str:
    titles = {
        "level1": "一级：ARMED（过热）",
        "level2": "二级：反转触发",
        "level3": "三级：确认",
        "invalidation": "信号失效",
    }
    level = event.get("level", 0)
    names = event.get("signals", [])
    lines = ["{} {}".format(tag, titles.get(event["type"], "监测事件")).strip(),
             "日期: {}".format(event.get("date", "")),
             "信号: {}".format(", ".join(names) if names else "无"),
             _metrics_text(row)]
    if event["type"] == "invalidation":
        lines.append("信号日: {}; 失效价位: 收盘价高于 ${:.2f}; 已过 {} 个交易日".format(
            event.get("signal_date", ""), float(event["signal_high"]), event.get("age_sessions", 0)
        ))
    elif level >= 2:
        high = float(event.get("signal_high", row["High"]))
        lines.append("失效价位: 收盘价 > ${:.2f}".format(high))
    if level == 2:
        lines.append("操作提示: 考虑平掉短期看涨 + 动用第二份看跌预算")
    if level >= 3:
        threshold = float(config["thresholds"]["confirmation"]["drawdown_for_instruction"])
        lines.append(
            "操作提示: 若相对60日高点回撤已达 {:.0%}，不要追，等反弹到 SMA10 附近再加仓".format(threshold)
        )
    return "\n".join(lines)


def _notify_events(dispatcher: NotificationDispatcher, events: list, row: pd.Series, config: dict, tag: str = "") -> None:
    for event in events:
        prefix = "MRNA {}".format(event.get("date", ""))
        if tag:
            prefix = tag.strip() + " " + prefix
        dispatcher.send(prefix, _alert_body(event, row, config, tag))


def _provisional_eval(frame: pd.DataFrame, index: int, state: dict, config: dict) -> Optional[dict]:
    row = frame.iloc[index]
    conditions = evaluate_conditions(frame, index, state, config)
    required = int(config["thresholds"]["overheat"]["required_count"])
    level1 = conditions["overheat"] if not state.get("armed") and len(conditions["overheat"]) >= required else []
    if state.get("armed") and conditions["overheat"]:
        level1 = []
    level2 = conditions["reversal"]
    level3 = conditions["confirmation"] if int(state.get("current_level", 0)) >= 2 else []
    swing_id = str(row.get("swing_id") or frame.index[index].date().isoformat())
    fired = state.get("fired_signals", {})
    level1 = [name for name in level1 if fired.get(name, {}).get("swing_id") != swing_id]
    level2 = [name for name in level2 if fired.get(name, {}).get("swing_id") != swing_id]
    level3 = [name for name in level3 if fired.get(name, {}).get("swing_id") != swing_id]
    level = 3 if level3 else (2 if level2 else (1 if level1 else 0))
    groups = {"level1": level1, "level2": level2, "level3": level3}
    signals = sorted(set(sum(groups.values(), [])))
    if not signals:
        return None
    session_date = frame.index[index].date().isoformat()
    regime_passes, regime_metrics = regime_filter_status(row, config)
    if not regime_passes:
        log_suppressed_signals(state, groups, swing_id, session_date, regime_metrics)
        LOGGER.info("Intraday signals on %s were logged only; parabolic regime filter failed", session_date)
        return None
    return {
        "date": session_date,
        "level": level,
        "groups": groups,
        "signals": signals,
        "signal_high": float(row["High"]),
    }


def _reconcile_provisional(state: dict, close_frame: pd.DataFrame, index: int, config: dict, dispatcher: NotificationDispatcher) -> set:
    date_str = close_frame.index[index].date().isoformat()
    provisional = [item for item in state.get("provisional", []) if item.get("date") == date_str]
    if not provisional:
        return set()
    state["provisional"] = [item for item in state.get("provisional", []) if item.get("date") != date_str]
    row = close_frame.iloc[index]
    regime_passes, regime_metrics = regime_filter_status(row, config)
    if not regime_passes:
        groups = {"level1": [], "level2": [], "level3": []}
        for item in provisional:
            for group, names in item.get("groups", {}).items():
                groups.setdefault(group, []).extend(names)
        swing_id = str(row.get("swing_id") or date_str)
        log_suppressed_signals(state, groups, swing_id, date_str, regime_metrics)
        LOGGER.info("Provisional signals on %s were suppressed at close by the regime filter", date_str)
        return set()
    conditions = evaluate_conditions(close_frame, index, state, config)
    confirmed = set()
    for item in provisional:
        confirmed_groups = {}
        failed_groups = {}
        for group, names in item["groups"].items():
            valid = set(names).intersection(conditions["overheat" if group == "level1" else "reversal" if group == "level2" else "confirmation"])
            if group == "level1" and len(conditions["overheat"]) < int(config["thresholds"]["overheat"]["required_count"]):
                valid = set()
            if group == "level3" and int(state.get("current_level", 0)) < 2:
                valid = set()
            confirmed_groups[group] = sorted(valid)
            failed_groups[group] = sorted(set(names) - valid)
            confirmed.update(valid)
        for tag, groups in (("【收盘确认】", confirmed_groups), ("【未成立】", failed_groups)):
            names = sorted(set(sum(groups.values(), [])))
            if not names:
                continue
            highest = 3 if groups["level3"] else (2 if groups["level2"] else 1)
            event = {
                "type": "level{}".format(highest), "level": highest,
                "signals": names, "date": date_str, "signal_high": float(row["High"]),
            }
            dispatcher.send("MRNA {} {}".format(tag, date_str), _alert_body(event, row, config, tag))
    return confirmed


def run_monitor(config: dict, requested_mode: str = "auto", now: Optional[datetime] = None) -> str:
    now = now or datetime.now(ZoneInfo(config["market"].get("timezone", "America/New_York")))
    local_now = now.astimezone(ZoneInfo(config["market"].get("timezone", "America/New_York")))
    today = local_now.date()
    dispatcher = NotificationDispatcher(config)
    mode = requested_mode
    if mode == "auto":
        mode = resolve_scheduled_mode(local_now, config)
        if mode is None:
            LOGGER.info("Outside the configured ET monitoring windows; skipping")
            return "skipped"
    if mode not in ("intraday", "close"):
        raise ValueError("mode must be auto, intraday, or close")
    session_schedule = _market_schedule(config, today, today)
    if session_schedule.empty:
        LOGGER.info("%s is not an NYSE session; skipping", today.isoformat())
        return "skipped"
    market_close = session_schedule.iloc[0]["market_close"]
    if market_close.tzinfo is None:
        market_close = market_close.tz_localize("UTC")
    market_close_local = market_close.tz_convert(ZoneInfo(config["market"].get("timezone", "America/New_York")))
    if mode == "intraday" and local_now >= market_close_local:
        LOGGER.info("The NYSE session has already closed; skipping the intraday check")
        return "skipped"
    if mode == "close" and local_now < market_close_local:
        LOGGER.info("The NYSE session has not closed yet; skipping the close check")
        return "skipped"
    try:
        raw = _fetch_frame(config, mode, today)
    except Exception as exc:
        message = "【数据异常】{} 行情获取失败，重试后仍未成功。{}".format(config["symbol"], str(exc))
        try:
            dispatcher.send("MRNA 数据异常", message)
        finally:
            raise RuntimeError(message) from exc
    frame = add_indicators(raw, config)
    schedule = _market_schedule(config, frame.index[0].date(), today + timedelta(days=7))
    frame = mark_weekly_final_sessions(frame, schedule)
    state_path = config["state"].get("path", "state.json")
    state = load_state(state_path)
    index = len(frame) - 1
    if mode == "intraday":
        candidate = _provisional_eval(frame, index, state, config)
        if candidate:
            existing = next((x for x in state["provisional"] if x.get("date") == candidate["date"]), None)
            prior_groups = existing.get("groups", {}) if existing else {}
            delta_groups = {
                group: sorted(set(names) - set(prior_groups.get(group, [])))
                for group, names in candidate["groups"].items()
            }
            delta_signals = sorted(set(sum(delta_groups.values(), [])))
            if not delta_signals:
                LOGGER.info("Same provisional signals already sent for %s", today.isoformat())
            else:
                merged = {
                    **candidate,
                    "groups": {
                        group: sorted(set(prior_groups.get(group, [])) | set(candidate["groups"].get(group, [])))
                        for group in ("level1", "level2", "level3")
                    },
                    "signals": sorted(set((existing or {}).get("signals", [])) | set(candidate["signals"])),
                }
                state["provisional"] = [x for x in state["provisional"] if x.get("date") != candidate["date"]]
                state["provisional"].append(merged)
                delta_level = 3 if delta_groups["level3"] else (2 if delta_groups["level2"] else 1)
                event = {
                    "type": "level{}".format(delta_level), "level": delta_level,
                    "date": candidate["date"], "signals": delta_signals,
                    "signal_high": candidate["signal_high"],
                }
                _notify_events(dispatcher, [event], frame.iloc[index], config, "【盘中预判】")
        save_state(state_path, state)
        return "intraday"

    confirmed_provisional = _reconcile_provisional(state, frame, index, config, dispatcher)
    alerts = process_close(frame, index, state, config)
    for event in alerts:
        remaining = [name for name in event.get("signals", []) if name not in confirmed_provisional]
        if event["type"] == "invalidation" or not event.get("signals") or remaining:
            event["signals"] = remaining if event.get("signals") else []
            _notify_events(dispatcher, [event], frame.iloc[index], config)
    save_state(state_path, state)
    return "close"
