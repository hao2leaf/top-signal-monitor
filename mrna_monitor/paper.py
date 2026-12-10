"""Only delivered, confirmed L3s become paper positions; backtests never seed this ledger."""
from pathlib import Path

import pandas as pd

from .l3_rules import switches
from .path_options import (
    UnavailableContract,
    advance,
    quote,
    sessions,
)
from .rule_paper import admission, make_book


def mark_positions(state, frame):
    exits = []
    for book in state.get("paper_l3", []):
        if book["status"] == "closed" and book.get("low_breached"):
            continue
        after = pd.Timestamp(book.get("checked_through", book["date"]))
        end = frame.index[-1]
        if end <= after:
            continue
        bars = frame.loc[frame.index > after]
        for year in range(after.year, end.year + 1):
            calendar = sessions(year)
            missing = calendar[(calendar > after) & (calendar <= end)].difference(bars.index)
            if len(missing):
                raise ValueError(f"模拟盘缺少 {missing[0].date()} 的收盘行情")
        for day, row in bars.iterrows():
            d = day.date().isoformat()
            if not book.get("low_breached") and row.Close < book["low"]:
                book["low_breached"] = d
                exits.append({"type": "l3_exit", "level": 3, "signals": book["signals"], "signal_date": book.get("source_signal_date", book["date"]),
                                  "signal_low": book["low"], "breach_day": d})
            if book["status"] == "open":
                remaining = (pd.Timestamp(book["expiry"]) - day).days
                mid, cost = quote(book, row.Close, row.rv20, remaining)
                advance(book, d, row.Close, mid, cost)
                book["marks"].append({"date": d, "close": float(row.Close), "mid": mid, "remaining": book["remaining"],
                                          "pnl_per_contract": 100 * book["pnl"]})
            book["checked_through"] = d
            if book["status"] == "closed" and book.get("low_breached"):
                break
    return exits


def cluster_for_signal(state, frame, gap):
    today = frame.index[-1].date().isoformat()
    last = state.get("paper_last_signal")
    i = frame.index.get_indexer([pd.Timestamp(last)])[0] if last else -1
    if i < 0 or len(frame) - 1 - i > gap:
        state["paper_cluster"] = today
    state["paper_last_signal"] = today
    return state["paper_cluster"]


def prepare_entry(state, frame, signals, config):
    study = config["backtest"]["study"]
    cluster = cluster_for_signal(state, frame, study["cluster_gap"])
    ledger = state.setdefault("paper_l3", [])
    day, row = frame.index[-1].date().isoformat(), frame.iloc[-1]
    opts = switches(config)
    gate = admission(ledger, cluster, day, {"date": day, "close": row.Close, "atr": row.get("atr14", 0)},
                     bool(opts and opts.cluster_add))
    if gate not in ("available", "additional"):
        state["paper_last_skip"] = ("cluster_position_open" if not (opts and opts.cluster_add)
                                    else gate)
        return False
    try:
        book = make_book(day, row.Close, row.Low, row.rv20, config, cluster, signals)
    except UnavailableContract:
        state["paper_last_skip"] = "specified_spread_unavailable"
        return False
    ledger.append(book)
    return True


def paper_lines(state):
    from .study_report import fmt, table
    lines = ["## 模拟盘（从部署后开始）", "",
             "只统计真实推送流程记录的收盘确认单。盘中预判是待确认委托，未计入收益。金额为每份 100 股合约的美元估值。", ""]
    for status, title in [("open", "未平仓"), ("closed", "已平仓")]:
        books = [b for b in state.get("paper_l3", []) if b["status"] == status]
        lines += [f"### {title}（{len(books)} 笔）", ""]
        if not books:
            lines += ["暂无记录。", ""]
            continue
        lines += table(["信号日", "簇首", "状态更新日", "到期日", "剩余份额", "净盈亏 $", "净收益率", "状态/原因"],
                       [[b["date"], b["cluster"], b["last_date"], b["expiry"], fmt(b["remaining"], True),
                         fmt(100 * b["pnl"]), fmt(b["roi"], True), b.get("reason", "逐日估值")] for b in books])
    return lines


def save_paper_report(state, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text("\n".join(paper_lines(state)).rstrip() + "\n", encoding="utf8")
    temp.replace(target)
