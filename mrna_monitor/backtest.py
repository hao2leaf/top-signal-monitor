import argparse
import logging
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from .config import load_config
from .indicators import add_indicators, mark_weekly_final_sessions
from .runtime import _market_schedule, _retry_fetch
from .state import empty_state, process_close


LOGGER = logging.getLogger(__name__)


def replay(frame: pd.DataFrame, config: dict):
    state = empty_state()
    events = []
    for index in range(len(frame)):
        alerts = process_close(frame, index, state, config)
        row = frame.iloc[index]
        for event in alerts:
            events.append({
                **event,
                "date": frame.index[index].date().isoformat(),
                "price": float(row["Close"]),
                "high": float(row["High"]),
                "distance60": _float(row.get("distance60")),
                "rsi14": _float(row.get("rsi14")),
                "volume_ratio": _float(row.get("volume_ratio")),
            })
    statuses = {(event.get("date"), tuple(event.get("signals", []))): event for event in state.get("level2_events", [])}
    return events, state, statuses


def _float(value):
    try:
        number = float(value)
        return number if pd.notna(number) else None
    except (TypeError, ValueError):
        return None


def _future_return(frame: pd.DataFrame, signal_date: str, sessions: int):
    try:
        index = frame.index.get_loc(pd.Timestamp(signal_date))
        if index + sessions >= len(frame):
            return None
        return (float(frame["Close"].iloc[index + sessions]) / float(frame["Close"].iloc[index]) - 1.0) * 100.0
    except (KeyError, TypeError):
        return None


def _status_for_event(event: dict, statuses: dict):
    record = statuses.get((event.get("date"), tuple(event.get("signals", []))))
    if not record and event.get("type") == "level3":
        candidates = [
            value for value in statuses.values()
            if value.get("swing_id") == event.get("swing_id") and value.get("date", "") <= event.get("date", "")
        ]
        if candidates:
            record = sorted(candidates, key=lambda value: value.get("date", ""))[-1]
    if not record:
        return "—"
    status = record.get("status", "active")
    if status == "invalidated":
        return "是（{}）".format(record.get("invalidated_date", ""))
    if status == "expired":
        return "否"
    return "未满10个交易日，观察中"


def _table_row(frame: pd.DataFrame, event: dict, statuses: dict) -> str:
    returns = [_future_return(frame, event["date"], days) for days in (5, 10, 20)]
    formatted = ["N/A" if value is None else "{:+.2f}%".format(value) for value in returns]
    return "| {date} | {signals} | ${price:.2f} | {r5} | {r10} | {r20} | {invalidated} |".format(
        date=event["date"], signals=", ".join(event.get("signals", [])), price=event["price"],
        r5=formatted[0], r10=formatted[1], r20=formatted[2], invalidated=_status_for_event(event, statuses),
    )


def _draw_candles(frame: pd.DataFrame, events: list, path: Path, start: date, end: date):
    plot = frame.loc[(frame.index.date >= start) & (frame.index.date <= end)]
    if plot.empty:
        return
    fig, ax = plt.subplots(figsize=(18, 8))
    x_values = mdates.date2num(plot.index.to_pydatetime())
    width = 0.62
    for x, (_, row) in zip(x_values, plot.iterrows()):
        rising = row["Close"] >= row["Open"]
        color = "#d9534f" if rising else "#2e8b57"
        ax.vlines(x, row["Low"], row["High"], color=color, linewidth=0.8)
        bottom = min(row["Open"], row["Close"])
        height = max(abs(row["Close"] - row["Open"]), 0.02)
        ax.add_patch(Rectangle((x - width / 2, bottom), width, height, facecolor=color, edgecolor=color, linewidth=0.6))
    styles = {"level2": ("^", "#ff7f0e", "Level 2"), "level3": ("v", "#1f77b4", "Level 3")}
    for kind, (marker, color, label) in styles.items():
        subset = [event for event in events if event.get("type") == kind and start.isoformat() <= event["date"] <= end.isoformat()]
        if subset:
            dates = pd.to_datetime([event["date"] for event in subset])
            prices = [event["price"] for event in subset]
            ax.scatter(dates, prices, marker=marker, color=color, s=70, label=label, zorder=5)
    ax.set_title("{} daily candles and deterministic signal markers".format("MRNA"))
    ax.set_ylabel("USD")
    ax.grid(True, alpha=0.2)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2 if (end - start).days > 450 else 1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def create_report(frame: pd.DataFrame, config: dict, output_path: str, chart_path: str, source_note: str = "yfinance"):
    peak_window = frame.loc[(frame.index >= "2021-08-01") & (frame.index <= "2021-08-31")]
    if peak_window.empty:
        peak_date, peak_high = "N/A", None
    else:
        peak_date = peak_window["High"].idxmax().date().isoformat()
        peak_high = float(peak_window["High"].max())

    historical = frame.loc[(frame.index >= "2020-01-01") & (frame.index <= "2022-06-30")]
    hist_events, hist_state, hist_statuses = replay(historical, config)
    level2 = [event for event in hist_events if event.get("type") == "level2"]
    level3 = [event for event in hist_events if event.get("type") == "level3"]
    invalidated_count = sum(1 for event in level2 if _status_for_event(event, hist_statuses).startswith("是"))
    valid = [
        event for event in level2
        if event["date"] >= peak_date and _status_for_event(event, hist_statuses) == "否"
    ] if peak_high is not None else []
    first_valid = valid[0] if valid else None
    if first_valid and peak_high is not None:
        peak_delta_days = (pd.Timestamp(first_valid["date"]) - pd.Timestamp(peak_date)).days
        peak_delta_sessions = int(historical.index.get_loc(pd.Timestamp(first_valid["date"])) - historical.index.get_loc(pd.Timestamp(peak_date)))
        peak_delta_price = first_valid["price"] - peak_high
        peak_delta_pct = peak_delta_price / peak_high
        comparison = "峰值日之后首个未在10个交易日内失效的二级信号为 {}（${:.2f}），8月峰值日为 {}（${:.2f}）；相差 {} 个交易日（{} 个日历日），价格差（信号收盘-峰值最高）${:+.2f}（{:+.1%}）。".format(
            first_valid["date"], first_valid["price"], peak_date, peak_high, peak_delta_sessions, peak_delta_days, peak_delta_price, peak_delta_pct
        )
    else:
        comparison = "峰值日之后未找到具有完整10个后续交易日且未失效的二级信号；或 2021 年 8 月峰值数据缺失。"

    all_events, all_state, all_statuses = replay(frame, config)
    latest_date = frame.index[-1].date()
    recent_start = latest_date - timedelta(days=365)
    stale_data = latest_date < date.today() - timedelta(days=365)
    recent_events = [event for event in all_events if event["date"] >= recent_start.isoformat()]
    recent_l2 = [event for event in recent_events if event.get("type") == "level2"]
    recent_l3 = [event for event in recent_events if event.get("type") == "level3"]
    end_day = latest_date
    chart_start = date(2020, 1, 1)
    _draw_candles(frame, hist_events + recent_events, Path(chart_path), chart_start, end_day)

    lines = [
        "# MRNA 见顶信号回测报告",
        "",
        "- 行情数据范围：{} 至 {}（{} 个交易日）".format(frame.index[0].date(), latest_date, len(frame)),
        "- 回测行情来源：{}。".format(source_note),
        "- 历史回放窗口：2020-01-01 至 2022-06-30；状态从窗口起点重置，指标使用前置历史热身。",
        "- 2021 年 8 月窗口内最高价：{}（日期 {}）。".format("N/A" if peak_high is None else "${:.2f}".format(peak_high), peak_date),
        "- 日/周 RSI 使用 Wilder 平滑；周线由日线按 W-FRI 重算，逐日回放使用当时的周内部分 K 线。波段点在右侧 5 根 K 线走完后才确认。",
        "- 二级失效价：信号日最高价；信号后 10 个交易日内若收盘价高于该价则失效。未来收益以信号日收盘价为基准。",
        "- 数据截止说明：可用数据最后交易日为 {}；{}".format(
            latest_date.isoformat(),
            "该数据落后当前日期超过 12 个月，最近 12 个月章节仅指数据末端前 12 个月，不代表当前最近 12 个月。" if stale_data else "该数据覆盖当前最近 12 个月。",
        ),
        "",
        "## 历史窗口摘要",
        "",
        "- 二级信号总次数：{}".format(len(level2)),
        "- 二级信号失效次数：{}".format(invalidated_count),
        "- {}".format(comparison),
        "",
        "### 二级信号",
        "",
        "| 日期 | 信号 | 收盘价 | 5日后 | 10日后 | 20日后 | 是否失效 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    lines += [_table_row(historical, event, hist_statuses) for event in level2] or ["| 无 | — | — | — | — | — | — |"]
    lines += ["", "### 三级信号", "", "| 日期 | 信号 | 收盘价 | 5日后 | 10日后 | 20日后 | 是否失效 |", "|---|---|---:|---:|---:|---:|---|"]
    lines += [_table_row(historical, event, hist_statuses) for event in level3] or ["| 无 | — | — | — | — | — | — |"]
    lines += [
        "",
        "## 最近 12 个月{}".format("（按数据末端回放）" if stale_data else ""),
        "",
        "窗口：{} 至 {}。本表基于从行情数据起点连续回放的状态。".format(recent_start.isoformat(), latest_date.isoformat()),
        "",
        "### 二级信号（{} 次）".format(len(recent_l2)),
        "",
        "| 日期 | 信号 | 收盘价 | 5日后 | 10日后 | 20日后 | 是否失效 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    lines += [_table_row(frame, event, all_statuses) for event in recent_l2] or ["| 无 | — | — | — | — | — | — |"]
    lines += ["", "### 三级信号（{} 次）".format(len(recent_l3)), "", "| 日期 | 信号 | 收盘价 | 5日后 | 10日后 | 20日后 | 是否失效 |", "|---|---|---:|---:|---:|---:|---|"]
    lines += [_table_row(frame, event, all_statuses) for event in recent_l3] or ["| 无 | — | — | — | — | — | — |"]
    lines += [
        "",
        "## 图表",
        "",
        "![MRNA 日线 K 线及二级/三级信号点]({})".format(Path(chart_path).name),
        "",
        "图中红色为收涨、绿色为收跌；橙色上三角为二级信号，蓝色下三角为三级信号。",
        "",
        "## 解释边界",
        "",
        "这是按 config.yaml 中的确定公式进行的历史回放，不包含滑点、佣金、盘中可成交性或期权损益。回测是规则检查，不代表未来表现。",
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"level2": len(level2), "invalidated": invalidated_count, "level3": len(level3), "recent_level2": len(recent_l2), "recent_level3": len(recent_l3), "peak_date": peak_date, "peak_high": peak_high}


def fetch_history(config: dict, start: date, end: date) -> pd.DataFrame:
    provider = __import__("mrna_monitor.provider", fromlist=["create_provider"]).create_provider(config)
    data_cfg = config["data"]
    return _retry_fetch(
        lambda: provider.fetch_daily(config["symbol"], start, end + timedelta(days=1)),
        int(data_cfg.get("retry_count", 3)), int(data_cfg.get("retry_delay_seconds", 3)),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay MRNA signals and write a Markdown report")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output")
    parser.add_argument("--chart")
    parser.add_argument("--start", default="2019-09-01", help="Include indicator warm-up history")
    parser.add_argument("--end", default=None)
    parser.add_argument("--input-csv", default=None, help="Optional OHLCV CSV with Date/Open/High/Low/Close/Volume columns")
    parser.add_argument("--source-note", default=None, help="Human-readable source note for the generated report")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    market_tz_name = config["market"].get("timezone", "America/New_York")
    try:
        from zoneinfo import ZoneInfo
        today = datetime.now(ZoneInfo(market_tz_name)).date()
    except ImportError:
        import pytz
        today = datetime.now(pytz.timezone(market_tz_name)).date()
    end = date.fromisoformat(args.end) if args.end else today
    start = date.fromisoformat(args.start)
    if args.input_csv:
        frame = pd.read_csv(args.input_csv, parse_dates=["Date"])
        frame = frame.rename(columns={"date": "Date", "Adj Close": "AdjClose"})
        frame = frame.set_index("Date").sort_index()
        csv_index = pd.DatetimeIndex(frame.index)
        if csv_index.tz is not None:
            csv_index = csv_index.tz_localize(None)
        frame.index = csv_index.normalize()
        source_note = args.source_note or "本地 CSV"
    else:
        frame = fetch_history(config, start, end)
        source_note = args.source_note or "yfinance"
    frame = frame.loc[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))]
    frame = add_indicators(frame, config)
    schedule = _market_schedule(config, frame.index[0].date(), frame.index[-1].date() + timedelta(days=7))
    frame = mark_weekly_final_sessions(frame, schedule)
    output = args.output or config["reports"]["backtest_markdown"]
    chart = args.chart or config["reports"]["backtest_chart"]
    summary = create_report(frame, config, output, chart, source_note)
    print("Report: {}".format(output))
    print("Chart: {}".format(chart))
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
