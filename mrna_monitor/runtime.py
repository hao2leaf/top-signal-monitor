import logging
import time
from copy import deepcopy
from datetime import date, datetime, timedelta

from .heartbeat import stamp

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - compatibility for older local runtimes
    from pytz import timezone as ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

from .indicators import add_indicators, mark_weekly_final_sessions
from .l3_rules import l2_title, switches
from .notifier import NotificationDispatcher
from .provider import create_provider
from .signals import regime_filter_status
from .state import load_state, process_close, save_state

LOGGER = logging.getLogger(__name__)


def _parse_clock(value: str) -> tuple[int, int]:
    hour, minute = value.split(":", 1)
    return int(hour), int(minute)


def resolve_scheduled_mode(now: datetime, config: dict) -> str | None:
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
        except Exception as exc:  # noqa: BLE001 - adapters raise different transport errors; retry all.
            last_error = exc
            LOGGER.warning("Data fetch attempt %s/%s failed (%s)", attempt, retry_count, type(exc).__name__)
            if attempt < retry_count:
                time.sleep(delay_seconds)
    raise RuntimeError(f"Market data failed after {retry_count} attempts: {last_error}")


def _fetch_frame(config: dict, mode: str, today: date) -> pd.DataFrame:
    data_cfg = config["data"]
    provider = create_provider(config)
    start = today - timedelta(days=int(data_cfg.get("history_years", 2)) * 365 + int(data_cfg.get("warmup_days", 120)))
    end = today + timedelta(days=1)

    def fetch_daily():
        frame = provider.fetch_daily(config["symbol"], start, end).loc[pd.Timestamp(start):pd.Timestamp(today)]
        if mode == "close" and pd.Timestamp(today) not in frame.index:
            raise RuntimeError(f"No completed daily candle for {today}")
        return frame

    frame = _retry_fetch(
        fetch_daily,
        int(data_cfg.get("retry_count", 3)),
        int(data_cfg.get("retry_delay_seconds", 3)),
    )
    min_sessions = int(data_cfg.get("history_years", 2)) * 230
    if len(frame) < min_sessions:
        raise RuntimeError(f"Only {len(frame)} daily rows received; at least {min_sessions} are required")
    if mode == "intraday":
        partial = _retry_fetch(
            lambda: provider.fetch_intraday(config["symbol"], today),
            int(data_cfg.get("retry_count", 3)),
            int(data_cfg.get("retry_delay_seconds", 3)),
        )
        partial.name = pd.Timestamp(today)
        frame = frame.loc[frame.index != pd.Timestamp(today)]
        frame = pd.concat([frame, partial.to_frame().T]).sort_index()
    return frame


def _metrics_text(row: pd.Series) -> str:
    def ratio(close_key: str, sma_key: str) -> str:
        close, average = row.get(close_key), row.get(sma_key)
        try:
            close, average = float(close), float(average)
            return f"{close / average - 1:+.1%}" if average else "N/A"
        except (TypeError, ValueError):
            return "N/A"

    distance = row.get("distance60")
    try:
        distance_text = f"{float(distance):.1%}"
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


def _l2_screen_text(row, config):
    passed, metrics = regime_filter_status(row, config)
    if not metrics["enabled"]:
        return "L2 参考筛选已关闭"

    def percent(value):
        return "数据不足" if value is None else f"{value:.2%}"

    def verdict(value):
        return "通过" if value else "未通过"

    settings = config["regime_filter"]
    high_days = settings.get("high_lookback_sessions", 252)
    high_label = "52 周" if high_days == 252 else f"{high_days} 个交易日"
    return_days = settings.get("return_lookback_sessions", 60)
    high = (
        f"① 高点条件{verdict(metrics['near_52w_high'])}。"
        f"距 {high_label}高点 {percent(metrics['distance_from_52w_high'])}，"
        f"要求 ≤ {percent(metrics['max_distance_from_52w_high'])}。"
    )
    growth = (
        f"② 涨幅条件{verdict(metrics['growth_ok'])}（两项满足其一）。"
        f"相对 SMA50 为 {percent(metrics['sma50_premium'])}，要求 ≥ {percent(metrics['min_sma50_premium'])}。"
        f"{return_days} 日涨幅为 {percent(metrics['return60'])}，要求 ≥ {percent(metrics['min_return'])}。"
    )
    return f"L2 参考筛选{verdict(passed)}\n{high}\n{growth}"


def _alert_body(event: dict, row: pd.Series, config: dict, tag: str = "") -> str:
    titles = {
        "level1": "一级：ARMED（过热）",
        "level2": "止盈/减仓提醒",
        "level3": "上升趋势回调买点",
        "invalidation": "信号失效",
    }
    event.get("level", 0)
    names = event.get("signals", [])
    lines = ["{} {}".format(tag, event.get("label", titles.get(event["type"], "监测事件"))).strip(),
             "日期: {}".format(event.get("date", "")),
             "信号: {}".format(", ".join(names) if names else "无"),
             _metrics_text(row)]
    if event["type"] == "l3_exit":
        lines.append(f"{event['breach_day']} 收盘跌破 {event['signal_date']} 信号日最低价 ${event['signal_low']:.2f}。")
    elif event["type"] == "invalidation":
        lines.append("信号日: {}; 失效价位: 收盘价高于 ${:.2f}; 已过 {} 个交易日".format(
            event.get("signal_date", ""), float(event["signal_high"]), event.get("age_sessions", 0)
        ))
    elif event["type"] == "level2":
        lines.append(_l2_screen_text(row, config))
        high = float(event.get("signal_high", row["High"]))
        lines.append(f"失效价位: 收盘价 > ${high:.2f}")
    elif event["type"] == "level3" and tag != "【未成立】":
        low = float(event.get("signal_low", row["Low"]))
        if event.get("candidate_date"):
            lines.append(f"候选日 {event['candidate_date']}，下一交易日开盘复核价差并记录。")
        lines.append(f"信号日最低价 ${low:.2f}，后续收盘低于该价时提醒「离场」。")
    lines.append("未验证，仅观察")
    if event.get("earnings"):
        lines.append(event["earnings"])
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


def _deliver(config, state, dispatcher, key, title, body, now):
    """Persist each channel acknowledgement so a partial delivery can be resumed."""
    path = config["state"]["path"]
    def acknowledge(channel):
        state.setdefault("partial_deliveries", {}).setdefault(key, []).append(channel)
        stamp(state, now)
        save_state(path, state)

    if not dispatcher.send(title, body, require_all=True,
                           already_sent=state.get("partial_deliveries", {}).get(key, []),
                           on_sent=acknowledge):
        raise RuntimeError("No notification channel configured")
    partial = state.get("partial_deliveries", {})
    partial.pop(key, None)
    if not partial:
        state.pop("partial_deliveries", None)


def run_monitor(config: dict, requested_mode: str = "auto", now: datetime | None = None,
                trade_date: date | None = None) -> str:
    if requested_mode not in ("auto", "close", "intraday", "health", "open"):
        raise ValueError(f"Unknown monitor mode: {requested_mode}")
    zone = ZoneInfo(config["market"]["timezone"])
    local = (now or datetime.now(zone)).astimezone(zone)
    today = local.date()
    path = config["state"]["path"]
    state = load_state(path)
    if requested_mode == "open":
        pending_mail = state.get("l3_mail_pending")
        if not pending_mail or pending_mail["day"] != today.isoformat():
            return "skipped"
        session = _market_schedule(config, today, today)
        if session.empty or local < session.iloc[0]["market_open"]:
            return "skipped"
        _process_session(config, state, NotificationDispatcher(config), "open", today, local)
        return "open"
    cursor = state.get("last_processed_date")
    first = date.fromisoformat(config["schedule"]["first_trade_date"])
    start = date.fromisoformat(cursor) + timedelta(days=1) if cursor else first

    if trade_date is not None:
        if trade_date < first or trade_date > today:
            raise ValueError(f"{trade_date} 不在可补跑范围内（起始日 {first}）")
        target = _market_schedule(config, trade_date, trade_date)
        if target.empty or target.iloc[0]["market_close"] > local:
            raise ValueError(f"{trade_date} 不是已收盘的 NYSE 交易日")
        if cursor and trade_date.isoformat() <= cursor:
            result = state.get("close_results", {}).get(trade_date.isoformat(), "旧版无每日摘要")
            LOGGER.info("%s 已处理，保留原结果：%s", trade_date, result)
            return "already_processed"

    # Include today even when no close is due, so previews use the actual open/close (including half days).
    calendar = _market_schedule(config, min(start, today), today)
    closed = calendar.loc[calendar["market_close"] <= local]
    pending = [day.date() for day in closed.index if day.date() >= start]
    dispatcher = NotificationDispatcher(config)
    if len(pending) >= int(config["schedule"]["missed_sessions"]) and not state.get("close_lag_since"):
        body = (f"最近已处理收盘日：{cursor or '无'}。有 {len(pending)} 个已收盘交易日待补，"
                f"从 {pending[0]} 到 {pending[-1]}。")
        _deliver(config, state, dispatcher, f"lag/{pending[0]}", "MRNA 监测中断：收盘处理滞后", body, local)
        state["close_lag_since"] = pending[0].isoformat()
        stamp(state, local)
        save_state(path, state)

    result = "skipped"
    for day in pending:
        if trade_date is not None and day > trade_date:
            break
        state = _process_session(config, state, dispatcher, "close", day, local, latest_close=day == pending[-1])
        result = "close"

    in_session = not calendar.empty and calendar.iloc[-1]["market_open"] <= local < calendar.iloc[-1]["market_close"]
    if trade_date is None and requested_mode in ("auto", "intraday") and in_session:
        _process_session(config, state, dispatcher, "intraday", today, local)
        return "intraday"
    if result == "skipped":
        LOGGER.info("无待补的已收盘交易日；last_processed_date=%s", cursor)
    return result


def _process_session(config, state, dispatcher, mode, today, local, *, latest_close=False):
    path = config["state"]["path"]
    day = today.isoformat()
    before = deepcopy(state)
    if state.get("delivery_day") != day:
        state.update(delivery_day=day, delivered=[])

    def send_once(key, title, body, *, smtp=None):
        if key not in state["delivered"]:
            target = dispatcher if smtp is None else dispatcher.for_email(smtp)
            if target is None:
                return
            _deliver(config, state, target, f"{day}/{key}", title, body, local)
            state["delivered"].append(key)
            stamp(state, local)
            save_state(path, state)
    try:
        raw = _fetch_frame(config, "intraday" if mode == "open" else mode, today)
    except Exception as exc:
        title = "盘中预判不可用" if mode == "intraday" else "数据异常"
        send_once("error:" + mode, "MRNA " + title, f"【{title}】{day} 获取行情失败：{exc}")
        raise
    frame = add_indicators(raw, config)
    schedule = _market_schedule(config, frame.index[0].date(), today + timedelta(days=7))
    frame = mark_weekly_final_sessions(frame, schedule)
    path_cfg = config.get("path_study", {})
    modern = bool(path_cfg and day >= path_cfg["effective_from"])
    if modern:
        from .paper import mark_positions, prepare_entry
        from .path_options import add_path_features
        frame = add_path_features(frame, config)
    def send_candidate_email(source, item, detail):
        source_row = frame.loc[pd.Timestamp(source)]
        source_codes = ", ".join(item["codes"])
        body = (f"{source} 收盘 L3 {source_codes}，信号簇 {item['cluster']} 内第 {item['ordinal']} 次。\n"
                f"{detail}。\n{_metrics_text(source_row)}")
        send_once("L3-email/" + source, f"MRNA L3 {source} {detail}", body, smtp=True)

    if state.get("l3_mail_pending"):
        from .l3_mail import opening_mail
        if opening_mail(state, frame, config, send_candidate_email):
            stamp(state, local)
            save_state(path, state)
    if mode == "open":
        return state
    idx = len(frame) - 1
    # Evaluate on a copy: partial bars never update confirmed history.
    proposed = deepcopy(state)
    opts = switches(config)
    delayed = bool(modern and opts and opts.confirmation_entry != "off")
    if delayed and mode == "close":
        from .rule_paper import fill_confirmed_open
        fill_confirmed_open(proposed, frame, config, opts)
    try:
        low_exits = mark_positions(proposed, frame) if modern and mode == "close" else []
    except ValueError as exc:
        send_once("paper-data:" + mode, "MRNA 数据异常", f"【数据异常】{day} 模拟盘估值失败：{exc}")
        raise
    disarms = []
    observer = {"on_sma200_disarm": disarms.append} if mode == "close" and config.get("level_reset_below_sma200") else {}
    events = process_close(frame, idx, proposed, config, **observer)
    groups = _group_events(events)
    formula_l3 = list(groups.get("level3", []))
    preview_ticket = None
    planned_l3 = None
    if delayed:
        candidates = groups.pop("level3", [])
        if mode == "close":
            from .rule_paper import decide_pending
            planned_l3 = decide_pending(proposed, frame, candidates, config, opts)
            if planned_l3:
                groups["level3"] = planned_l3["codes"]
    elif modern and groups.get("level3"):
        if not prepare_entry(proposed, frame, groups["level3"], config):
            proposed["signal_log"].append({"date": day, "level": 3, "signals": groups["level3"], "status": proposed["paper_last_skip"]})
            del groups["level3"]
        elif mode == "intraday":
            preview_ticket = dict(proposed["paper_l3"][-1], status="pending_close")
    previews = [p for p in state["provisional"] if p["date"] == day]
    previous = {key: {name for p in previews for name in p["groups"].get(key, [])}
                for key in ("level1", "level2", "level3")}
    earnings = None
    def notify(kind, names, tag, original=None):
        nonlocal earnings
        if not names:
            return
        event = dict(original or {}, type=kind, signals=sorted(names), date=day)
        event.setdefault("level", int(kind[-1]) if kind.startswith("level") else 2)
        label = {"level2": "L2 中期看跌观察", "level3": "L3 短期反弹观察"}.get(kind, "监测事件")
        if modern:
            from .earnings import upcoming_text
            if earnings is None:
                earnings = upcoming_text(config["symbol"], day, path_cfg["earnings_window_days"])
            label = {"level2": "止盈/减仓提醒", "level3": "上升趋势回调买点",
                     "l3_exit": "离场", "invalidation": "L2 信号失效"}.get(kind, label)
            if kind == "level3" and planned_l3:
                label = "L3 入场确认 · 下一交易日开盘"
                event.update(candidate_date=planned_l3["date"], signal_low=planned_l3["low"])
            event.update(label=label, earnings=earnings)
        if kind == "level2" and opts and opts.label_l2_strength:
            strength = next((e["strength"] for e in events if e.get("type") == kind and "strength" in e),
                            next((p["l2_strength"] for p in previews if p.get("l2_strength")), None))
            label = l2_title(strength)
            event["label"] = label
        key = "/".join([tag, kind, str(event.get("signal_date", "")), *event["signals"]])
        smtp = None
        if kind == "level3" and tag in ("【盘中预判】", "【未成立】") and config.get("l3_alert_mode") == "cluster_or_fill":
            smtp = False
        send_once(key, f"MRNA {tag}{label} {day}", _alert_body(event, frame.iloc[idx], config, tag), smtp=smtp)
    for event in low_exits:
        notify("l3_exit", event["signals"], "【收盘确认】", event)
    for kind, prior in previous.items():
        current = set(groups.get(kind, []))
        if mode == "intraday":
            notify(kind, current - prior, "【盘中预判】")
        else:
            if modern:
                notify(kind, current, "【收盘确认】")
            else:
                notify(kind, prior & current, "【收盘确认】")
            notify(kind, prior - current, "【未成立】")
            if not modern:
                notify(kind, current - prior, "【收盘确认】")
    if mode == "intraday":
        # Keep an audit of blocked previews without creating confirmed L2 parents.
        new_entries = proposed["signal_log"][len(state["signal_log"]):]
        preview_status = {"suppressed_by_regime": "provisional_l2_suppressed",
                          "blocked_by_sma200": "provisional_l3_blocked_by_sma200",
                          "cluster_position_open": "provisional_cluster_position_open",
                          "specified_spread_unavailable": "provisional_spread_unavailable"}
        for item in new_entries:
            if item["status"] in preview_status:
                audit = dict(item, status=preview_status[item["status"]])
                if not any(all(entry.get(k) == audit.get(k) for k in
                               ("date", "status", "signal", "signals", "swing_id")) for entry in state["signal_log"]):
                    state["signal_log"].append(audit)
        merged = {k: sorted(v | set(groups.get(k, []))) for k, v in previous.items()}
        if any(merged.values()):
            ticket = preview_ticket or next((p["paper_ticket"] for p in previews if p.get("paper_ticket")), None)
            state["provisional"] = [{"date": day, "groups": merged, "paper_ticket": ticket}]
            if opts and opts.label_l2_strength:
                strength = next((e.get("strength") for e in events if e["type"] == "level2"),
                                next((p.get("l2_strength") for p in previews if p.get("l2_strength")), None))
                if strength:
                    state["provisional"][0]["l2_strength"] = strength
    else:
        for event in events:
            if event["type"] == "invalidation":
                notify("invalidation", event["signals"], "【信号失效】", event)
        for reset in disarms:
            body = (f"{day} 收盘 ${reset['close']:.2f}，低于 SMA200 ${reset['sma200']:.2f}。"
                    f"ARMED 始于 {reset['armed_since']}，清除前级别 {reset['level']}，收盘资格已清空。")
            send_once("sma200-disarm", f"MRNA 资格失效（收破 SMA200） {day}", body, smtp=True)
        mail_item = None
        if modern and not delayed and formula_l3:
            from .l3_mail import closing_mail

            def email_candidate(source, item, detail):
                # A filled native paper position already used the normal multi-channel notice.
                if source == day and groups.get("level3"):
                    return
                send_candidate_email(source, item, detail)

            paper_status = "filled" if groups.get("level3") else proposed.get("paper_last_skip", "")
            mail_item = closing_mail(proposed, frame, config, formula_l3, paper_status, email_candidate)
        proposed["delivered"] = state["delivered"]
        if "partial_deliveries" in state:
            proposed["partial_deliveries"] = state["partial_deliveries"]
        else:
            proposed.pop("partial_deliveries", None)
        state = proposed
        state["provisional"] = []
        if modern:
            from pathlib import Path

            from .paper import save_paper_report
            save_paper_report(state, Path(config["reports"]["directory"]) / "paper.md")
        result = {"close": float(frame.iloc[idx]["Close"]), "level": state["current_level"],
                  "alerts": {key: sorted(value) for key, value in groups.items() if value},
                  "events": [e["type"] for e in low_exits + events if e["type"] in ("l3_exit", "invalidation")]}
        if latest_close:
            state.pop("close_lag_since", None)
        state.setdefault("close_results", {})[day] = result
        if disarms:
            result["sma200_disarm"] = disarms[0]
        if mail_item:
            result["l3_mail"] = mail_item
            if mail_item.get("summary"):
                from .l3_mail import save_digest
                save_digest(state, Path(config["reports"]["directory"]) / "l3_daily_summary.md")
        LOGGER.info("收盘检查 %s：%s", day, result)
    state["last_success_session"] = day
    state.pop("outage_since", None)
    if state != before:
        stamp(state, local)
        save_state(path, state)
    return state
