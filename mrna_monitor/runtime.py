from copy import deepcopy
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from .heartbeat import stamp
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
from .state import load_state, process_close, save_state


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
        "level2": "L2 中期看跌观察",
        "level3": "L3 短期反弹观察",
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
    elif event["type"] == "level2":
        high = float(event.get("signal_high", row["High"]))
        lines.append("失效价位: 收盘价 > ${:.2f}".format(high))
    lines.append("未验证，仅观察")
    return "\n".join(lines)


def _group_events(events):
    return {e["type"]: e["signals"] for e in events if e["type"].startswith("level")}


def check_health(config, state, local_now, dispatcher):
    """Count finished monitoring days strictly after the most recent success."""
    today = local_now.date()
    baseline = state.get("last_success_session") or state.get("last_processed_date")
    start = date.fromisoformat(baseline) + timedelta(days=1) if baseline else date.fromisoformat(state["monitoring_since"])
    if start > today or state.get("outage_since") == start.isoformat():
        return
    sessions = _market_schedule(config, start, today)
    # Today is still recoverable until the last configured close window ends.
    finished = sum(day.date() < today or (local_now.hour, local_now.minute) >
                   _parse_clock(config["schedule"]["close_window_end"]) for day in sessions.index)
    if finished >= int(config["schedule"].get("missed_sessions", 2)):
        body = f"自 {start} 起已有 {finished} 个交易日没有成功检查。请查看 Actions 日志。"
        if not dispatcher.send("MRNA 监测中断", body):
            raise RuntimeError("No channel available for outage alert")
        state["outage_since"] = start.isoformat()


def run_monitor(config: dict, requested_mode: str = "auto", now: Optional[datetime] = None) -> str:
    zone = ZoneInfo(config["market"].get("timezone", "America/New_York"))
    local = (now or datetime.now(zone)).astimezone(zone)
    today = local.date()
    path = config["state"]["path"]
    state = load_state(path)
    stamp(state, local)
    save_state(path, state)
    dispatcher = NotificationDispatcher(config)
    check_health(config, state, local, dispatcher)
    save_state(path, state)
    if requested_mode == "health":
        return "health"
    mode = requested_mode
    if mode == "auto":
        mode = resolve_scheduled_mode(local, config)
        cron = os.getenv("MONITOR_CRON")
        if cron and mode:
            minutes, utc_hour, *_ = cron.split()
            expected_hour = 15 if minutes == "0,15,30" else 16
            slot = local.replace(hour=expected_hour, minute=0)
            if int(utc_hour) != slot.astimezone(timezone.utc).hour or mode != ("intraday" if expected_hour == 15 else "close"):
                mode = None
    if not mode:
        LOGGER.info("Outside scheduled ET slots")
        return "skipped"
    if mode not in ("intraday", "close"):
        raise ValueError("Unknown monitor mode")
    session = _market_schedule(config, today, today)
    if session.empty or (mode == "close") != (local >= session.iloc[0]["market_close"]):
        return "skipped"
    day = today.isoformat()
    if state.get("last_processed_date") == day:
        return "skipped"
    if state.get("delivery_day") != day:
        state.update(delivery_day=day, delivered=[])
    def send_once(key, title, body):
        if key not in state["delivered"]:
            if not dispatcher.send(title, body):
                raise RuntimeError("No notification channel configured")
            state["delivered"].append(key)
            save_state(path, state)
    try:
        raw = _fetch_frame(config, mode, today)
    except Exception as exc:
        title = "盘中预判不可用" if mode == "intraday" else "数据异常"
        send_once("error:" + mode, "MRNA " + title, f"【{title}】{day} 获取行情失败：{exc}")
        raise
    frame = add_indicators(raw, config)
    schedule = _market_schedule(config, frame.index[0].date(), today + timedelta(days=7))
    frame = mark_weekly_final_sessions(frame, schedule)
    idx = len(frame) - 1
    # Evaluate on a copy: partial bars never update confirmed history.
    proposed = deepcopy(state)
    events = process_close(frame, idx, proposed, config)
    groups = _group_events(events)
    previews = [p for p in state["provisional"] if p["date"] == day]
    previous = {key: {name for p in previews for name in p["groups"].get(key, [])}
                for key in ("level1", "level2", "level3")}
    def notify(kind, names, tag, original=None):
        if not names:
            return
        event = dict(original or {}, type=kind, signals=sorted(names), date=day)
        event.setdefault("level", int(kind[-1]) if kind.startswith("level") else 2)
        label = {"level2": "L2 中期看跌观察", "level3": "L3 短期反弹观察"}.get(kind, "监测事件")
        key = "/".join([tag, kind, str(event.get("signal_date", "")), *event["signals"]])
        send_once(key, f"MRNA {tag}{label} {day}", _alert_body(event, frame.iloc[idx], config, tag))
    for kind, prior in previous.items():
        current = set(groups.get(kind, []))
        if mode == "intraday":
            notify(kind, current - prior, "【盘中预判】")
        else:
            notify(kind, prior & current, "【收盘确认】")
            notify(kind, prior - current, "【未成立】")
            notify(kind, current - prior, "【收盘确认】")
    if mode == "intraday":
        # Keep an audit of blocked previews without creating confirmed L2 parents.
        new_entries = proposed["signal_log"][len(state["signal_log"]):]
        for item in new_entries:
            if item["level"] == 2 and item["status"] == "suppressed_by_regime":
                audit = dict(item, status="provisional_l2_suppressed")
                if not any(entry.get("date") == day and entry.get("status") == audit["status"]
                           and entry.get("signal") == item["signal"] and entry.get("swing_id") == item["swing_id"]
                           for entry in reversed(state["signal_log"])):
                    state["signal_log"].append(audit)
        merged = {k: sorted(v | set(groups.get(k, []))) for k, v in previous.items()}
        if any(merged.values()):
            state["provisional"] = [{"date": day, "groups": merged}]
    else:
        for event in events:
            if event["type"] == "invalidation":
                notify("invalidation", event["signals"], "【信号失效】", event)
        proposed["delivered"] = state["delivered"]
        state = proposed
        state["provisional"] = []
    state["last_success_session"] = day
    state.pop("outage_since", None)
    save_state(path, state)
    return mode
