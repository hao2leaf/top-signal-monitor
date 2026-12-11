"""Delivery ledger, finalized daily observations, provisional alerts and the Saturday email."""

import json
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd


def load_state(path):
    if not path.exists():
        return {"version": 2, "symbols": {}, "outbox": {}, "delivered": {}}
    state = json.loads(path.read_text(encoding="utf8"))
    if state.get("version") != 2:
        raise ValueError("需要用 R2 基线初始化状态")
    return state


def save_state(path, state):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(temp, path)


def symbol_state(state, symbol):
    return state["symbols"].setdefault(symbol, {"through": "", "recent": {}, "preview": {}})


def queue(state, key, title, body, channels="all"):
    if key not in state["delivered"]:
        state["outbox"].setdefault(key, {"title": title, "body": body, "channels": channels, "sent": []})


def event_text(event, *, detailed=False):
    kind = event["kind"]
    if kind in ("L2", "L3"):
        text = f"{kind} {'+'.join(event['codes'])}，簇首 {event['cluster']}"
        if kind == "L3":
            text += f"，前 10 日有 {event['above']} 日收在 SMA20 上方，信号日低点 {event['low']:.2f}"
            if detailed and event.get("sma200") is not None:
                text += f"\nSMA200 为 {event['sma200']:.2f}，距 60 日高点回撤 {event['drawdown']:.2%}。"
            return text
        def yes(value):
            return "通过" if value else "未通过"
        text += f"，参考筛选{yes(event['screen'])}（距年高项{yes(event['near_high'])}，涨幅项{yes(event['growth'])}）"
        metrics = event.get("metrics", {})
        if detailed and metrics.get("enabled"):
            def pct(key):
                return "暂无" if metrics[key] is None else f"{metrics[key]:.1%}"
            text += (f"\n距 52 周高点 {pct('distance_from_52w_high')}（≤ {pct('max_distance_from_52w_high')}）。"
                     f"\n高于 SMA50 {pct('sma50_premium')}（≥ {pct('min_sma50_premium')}），"
                     f"60 日涨幅 {pct('return60')}（≥ {pct('min_return')}），两者取一。")
        if detailed and "high" in event:
            text += f"\n信号日最高价 {event['high']:.2f} 美元。"
        return text
    if "source" in event:
        return f"{kind}，原信号 {event['source']}，参考价 {event['reference']:.2f}"
    return f"{kind}，当日 SMA200 为 {event['reference']:.2f}"


def record(state, symbol, observations, *, seed=False):
    book = symbol_state(state, symbol)
    if not observations:
        raise ValueError(f"{symbol} 无可用收盘")
    latest = max(observations)
    old = book["through"]
    for day, observation in sorted(observations.items()):
        if old and day <= old:
            continue
        events = observation["events"]
        book["recent"][day] = observation
        if not seed and (old or day == latest):
            for event in events:
                kind = event["kind"]
                key = f"close/{symbol}/{day}/{kind}/{event.get('source', '')}"
                title = f"[R2 收盘] {symbol} {kind} {day}"
                body = f"{symbol} · {day} 美股收盘 {observation['close']:.2f} 美元\n{event_text(event, detailed=True)}"
                if kind in ("L2", "L3"):
                    body += "\n" + ("本日为信号簇首。" if event["cluster"] == day else "本日为同簇内的新信号。")
                queue(state, key, title, body)
            preview = book["preview"].get(day, {})
            for kind, codes in preview.items():
                confirmed = {c for e in events if e["kind"] == kind for c in e["codes"]}
                gone = sorted(set(codes) - confirmed)
                if gone:
                    queue(state, f"cancel/{symbol}/{day}/{kind}", f"[R2 盘中预判未成立] {symbol} {kind} {day}",
                          f"{symbol} {day} {'+'.join(gone)} 的盘中预判在收盘时未成立。", "all" if kind == "L2" else "other")
        book["preview"].pop(day, None)
    book["through"] = max(old, latest)
    cutoff = (date.fromisoformat(book["through"]) - timedelta(days=90)).isoformat()
    book["recent"] = {d: row for d, row in book["recent"].items() if d >= cutoff}


def provisional(state, symbol, day, observation):
    book = symbol_state(state, symbol)
    if day <= book["through"]:
        return
    for e in observation["events"]:
        kind = e["kind"]
        if kind not in ("L2", "L3"):
            continue
        previous = book["preview"].setdefault(day, {}).setdefault(kind, [])
        new = sorted(set(e["codes"]) - set(previous))
        if new:
            previous.extend(new)
            queue(state, f"preview/{symbol}/{day}/{kind}/{'+'.join(new)}",
                  f"[R2 盘中预判] {symbol} {kind} {day}", f"临时日线 {observation['close']:.2f} 美元。\n{event_text(e, detailed=True)}\n当日收盘再核定。",
                  "all" if kind == "L2" else "other")


def report_friday(now):
    local = pd.Timestamp(now).tz_convert("Asia/Shanghai")
    saturday = local.date() - timedelta(days=(local.weekday() - 5) % 7)
    if local.date() == saturday and (local.hour, local.minute) < (10, 17):
        saturday -= timedelta(days=7)
    return saturday - timedelta(days=1)


def weekly_summary(symbols, state, schedule, friday):
    monday = friday - timedelta(days=4)
    sessions = schedule.loc[str(monday):str(friday)].index.strftime("%Y-%m-%d").tolist()
    earlier = schedule.loc[:str(monday - timedelta(days=1))].index
    previous_close = str(earlier[-1].date()) if len(earlier) else None
    title = f"[R2 周报] {monday} 至 {friday} · 美股 L2 / L3"
    body = [f"美东交易周 {monday} 至 {friday}，按正式收盘信号统计。", ""]
    for symbol in symbols:
        recent = state["symbols"].get(symbol, {}).get("recent", {})
        covered = [d for d in sessions if d in recent]
        missing = [d for d in sessions if d not in recent]
        events = [(d, e) for d in covered for e in recent[d]["events"] if e["kind"] in ("L2", "L3")]
        counts = {k: sum(e["kind"] == k for _, e in events) for k in ("L2", "L3")}
        label = "已核实交易日" if missing else "本周"
        body.append(f"{symbol}　{label} L2 {counts['L2']} 次，L3 {counts['L3']} 次　行情 {len(covered)}/{len(sessions)} 日")
        if covered:
            last = covered[-1]
            line = f"  {last} 收盘 {recent[last]['close']:.2f} 美元"
            if previous_close in recent and not missing:
                line += f"，较前一交易周收盘 {recent[last]['close']/recent[previous_close]['close']-1:+.2%}"
            body.append(line)
        body.extend(f"  {day}　{event_text(e)}" for day, e in events)
        if missing:
            body.append("  行情待核实：" + "、".join(missing))
        elif not events:
            body.append("  本周无 L2、L3 收盘信号。" if sessions else "  本周交易所休市。")
        body.append("")
    return title, "\n".join(body).strip()


def flush(state, path: Path, dispatcher):
    failures = []
    for key, item in list(state["outbox"].items()):
        selected = dispatcher if item["channels"] == "all" else dispatcher.for_email(item["channels"] == "email")
        if selected is None and item["channels"] == "other":
            del state["outbox"][key]
            save_state(path, state)
            continue
        def mark(channel):
            item["sent"].append(channel)
            save_state(path, state)
        try:
            if selected is None or not selected.send(item["title"], item["body"], require_all=True,
                    already_sent=item["sent"], on_sent=mark, message_key=key):
                raise RuntimeError("未配置所需通知渠道")
        except Exception as exc:
            failures.append(f"{key}：{exc}")
            continue
        state["delivered"][key] = list(item["sent"])
        del state["outbox"][key]
        save_state(path, state)
    return failures
