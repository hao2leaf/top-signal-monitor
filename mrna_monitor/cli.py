import argparse
import logging
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

from .engine import replay
from .market import calendar, current_candle, prices
from .notifier import NotificationDispatcher
from .service import flush, load_state, provisional, queue, record, report_friday, save_state, symbol_state, weekly_summary

ROOT = Path(__file__).resolve().parents[1]


def validate_symbols(symbols):
    if not isinstance(symbols, list) or not symbols or any(
        not isinstance(s, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", s) for s in symbols
    ) or len(set(symbols)) != len(symbols):
        raise ValueError("symbols 应为互不重复的美股代码列表")


def config_at(root):
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
    validate_symbols(config["symbols"])
    return config


def run(root, state_path, mode, now, *, requested=None, offline=False, dispatcher=None, selected_symbols=None):
    config = config_at(root)
    symbols = config["symbols"]
    if selected_symbols is not None:
        if mode not in ("backtest", "weekly-preview"):
            raise ValueError("--symbols 只适用于 backtest 或 weekly-preview")
        validate_symbols(selected_symbols)
        symbols = selected_symbols
    if dispatcher is None:
        dispatcher = NotificationDispatcher(config)
    if mode == "check-smtp":
        if not dispatcher.for_email(True):
            raise RuntimeError("缺少 SMTP_HOST、SMTP_FROM 或 SMTP_TO 配置")
        print("Weekly SMTP configuration available (no message sent).")
        return
    if mode == "test":
        if not dispatcher.send("R2 预警渠道测试", "监测标的：" + "、".join(symbols), require_all=True):
            raise RuntimeError("无可用通知渠道")
        return
    state = load_state(state_path)
    stamp = pd.Timestamp(now)
    local = stamp.tz_convert("America/New_York")
    today = local.date()
    schedule = calendar(config, config["history_start"], today + timedelta(days=9))
    complete = schedule[schedule.market_close + pd.Timedelta(minutes=20) <= stamp]
    if complete.empty:
        raise ValueError("当前时点前没有已收盘交易日")
    last = complete.index[-1].date()
    friday = report_friday(stamp)
    weekly = mode in ("weekly", "weekly-preview")
    if requested:
        if requested > last:
            raise ValueError(f"指定日期晚于最新可用收盘 {last}")
        if weekly:
            if requested.weekday() != 4:
                raise ValueError("周报截止日须为该交易周的周五")
            friday = requested
        elif pd.Timestamp(requested) not in complete.index:
            raise ValueError("指定日期不是已收盘交易日")
        last = requested if not weekly else complete.loc[:str(friday)].index[-1].date()
    elif weekly:
        last = complete.loc[:str(friday)].index[-1].date()
    if mode == "weekly" and state.get("weekly_from", "") > str(friday):
        return
    live_preview = False
    if mode in ("auto", "intraday") and not offline and requested is None and pd.Timestamp(today) in schedule.index:
        session = schedule.loc[str(today)]
        live_preview = session.market_close - pd.Timedelta(hours=1) <= stamp < session.market_close
    current = str(last)
    problems = []
    for symbol in symbols:
        book = symbol_state(state, symbol)
        missing_week = weekly and any(d not in book["recent"] for d in schedule.loc[str(friday-timedelta(days=4)):str(friday)].index.strftime("%Y-%m-%d"))
        refresh = book["through"] < current or mode in ("seed", "backtest") or missing_week
        if not refresh and not live_preview:
            continue
        try:
            bars = prices(root, symbol, config, schedule, current, offline=offline)
            start = min(book["through"] or current, str(last - timedelta(days=90)))
            if mode == "backtest":
                start = config["study_start"]
            results = replay(bars, schedule, config, start)
            if mode == "backtest":
                from .history import write_history
                write_history(root, symbol, bars, results)
                continue
            if refresh:
                record(state, symbol, results, seed=mode in ("seed", "weekly-preview"))
                if missing_week:
                    for d in schedule.loc[str(friday-timedelta(days=4)):str(friday)].index.strftime("%Y-%m-%d"):
                        if d in results:
                            book["recent"].setdefault(d, results[d])
            if live_preview:
                partial = current_candle(symbol, str(today), schedule, stamp)
                with_partial = pd.concat([bars, partial])
                preview = replay(with_partial, schedule, config, str(today))
                provisional(state, symbol, str(today), preview[str(today)])
        except Exception as exc:
            logging.exception("%s 无法完成行情检查", symbol)
            problems.append(f"{symbol}: {exc}")
            if mode == "health" and (not book["through"] or len(complete.loc[book["through"]:]) > 2):
                queue(state, f"health/{symbol}/{current}", f"[R2 行情延迟] {symbol} {current}",
                      f"最近确认 {book['through'] or '暂无'}，期望 {current}。请查看 GitHub Actions 行情任务。")
    if weekly:
        title, body = weekly_summary(symbols, state, schedule, friday)
        if mode == "weekly-preview":
            print(title + "\n\n" + body)
        else:
            queue(state, "weekly/" + str(friday), title, body, "email")
    if mode == "seed":
        if problems:
            raise RuntimeError(" / ".join(problems))
        state["weekly_from"] = str(last + timedelta(days=(4-last.weekday()) % 7))
    if mode not in ("weekly-preview", "backtest"):
        save_state(state_path, state)
        if mode != "seed":
            problems.extend(flush(state, state_path, dispatcher))
    if problems:
        raise RuntimeError(" / ".join(problems))


def main():
    parser = argparse.ArgumentParser(description="美股 R2 预警与周报")
    parser.add_argument("--mode", choices=("auto","close","intraday","health","weekly","weekly-preview","backtest","seed","check-smtp","test"), default="auto")
    parser.add_argument("--trade-date", type=date.fromisoformat)
    parser.add_argument("--symbols", nargs="+", help="本次回放或预览要读取的美股代码")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--test-notify", action="store_true")
    parser.add_argument("--state", type=Path, default=ROOT/"state.json")
    args = parser.parse_args()
    if args.mode == "seed" and not (args.trade_date and args.offline):
        parser.error("初始化需要指定 --offline 与 --trade-date")
    if args.mode == "seed" and args.state.exists():
        parser.error("请为初始化选择新的状态文件，以保留现有发送记录")
    if args.test_notify and args.trade_date:
        parser.error("渠道测试与指定补跑日期须分别执行")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(ROOT, args.state, "test" if args.test_notify else args.mode, datetime.now(timezone.utc),
        requested=args.trade_date, offline=args.offline, selected_symbols=args.symbols)


if __name__ == "__main__":
    main()
