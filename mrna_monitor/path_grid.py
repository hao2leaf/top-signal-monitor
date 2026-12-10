from dataclasses import asdict
from functools import lru_cache

import numpy as np
import pandas as pd

from .path_options import (
    Rule,
    UnavailableContract,
    advance,
    can_enter,
    open_contract,
    quote,
    rules,
    sessions,
)
from .study import cluster_events


def clustered_stream(index, events, gap):
    clusters = cluster_events(index, events, gap)
    starts = {c["i"]: c["date"] for c in clusters}
    stream = []
    for event in sorted(events, key=lambda e: e["date"]):
        i = index.get_loc(pd.Timestamp(event["date"]))
        if i in starts:
            cluster = starts[i]
        stream.append((i, cluster))
    return stream


class PathMarket:
    def __init__(self, frame, cfg, rate, calendar):
        self.frame, self.cfg, self.rate, self.calendar = frame, cfg, rate, calendar
        self.days = [d.date().isoformat() for d in frame.index]
        self.tape = lru_cache(maxsize=8192)(self._tape)

    def _tape(self, i, kind, dte, delta, factor):
        frame = self.frame
        seed = Rule(kind, dte, delta, "", "", 0)
        try:
            book = open_contract(self.days[i], frame.Close.iat[i], frame.Low.iat[i], frame.rv20.iat[i],
                                 seed, factor, self.cfg, self.rate)
        except UnavailableContract:
            return None, (), 0
        expiry = pd.Timestamp(book["expiry"])
        days = sessions(expiry.year)
        if frame.index[i].year != expiry.year:
            days = sessions(frame.index[i].year).append(days)
        life = int(((days > frame.index[i]) & (days <= expiry)).sum())
        tape = []
        for j in range(i + 1, min(len(frame), i + life + 1)):
            remaining = (expiry - frame.index[j]).days
            if remaining < 0:
                raise ValueError("Incomplete daily history before option expiry")
            spot = frame.Close.iat[j]
            tape.append((self.days[j], spot, *quote(book, spot, frame.rv20.iat[j], remaining)))
        return book, tape, life

    def trades(self, stream, level, rule, factor):
        closed, open_count, unavailable, busy = [], 0, 0, {}
        for i, cluster in stream:
            day = self.days[i]
            if cluster in busy and (level == 2 or not can_enter(busy[cluster], day)):
                continue
            template, tape, life = self.tape(i, rule.kind, rule.dte, rule.delta, factor)
            if template is None:
                unavailable += 1
                continue
            book = dict(template, rule=asdict(rule), fills=[])
            for d, spot, mid, cost in tape:
                advance(book, d, spot, mid, cost)
                if book["status"] == "closed":
                    break
            busy[cluster] = book.get("exit_date")
            if book["status"] == "open":
                open_count += 1
                continue
            group, events = self.calendar.classify(day, book["exit_date"])
            closed.append({"entry": day, "exit": book["exit_date"], "cluster": cluster, "roi": book["roi"],
                               "pnl": 100 * book["pnl"], "debit": book["debit"], "strikes": "/".join(f"{k:.2f}" for k in book["strikes"]),
                               "age": book["age"], "reason": book["reason"], "expiry": book["expiry"],
                               "cap": "实际持有到到期（若未提前退出）" if life < rule.hold else "时间窗内",
                               "events": events, "event_group": group,
                               "fills": "; ".join(f"{f['date']} {f['fraction']:.0%} {f['reason']}" for f in book["fills"])})
        return closed, open_count, unavailable


def score(trades):
    a = np.asarray([t["roi"] for t in trades])
    if not len(a):
        return {"n": 0, "win": np.nan, "ratio": np.nan, "ev": np.nan}
    win, loss = a[a > 0], a[a < 0]
    return {"n": len(a), "win": (a > 0).mean(), "ratio": win.mean() / -loss.mean() if len(win) and len(loss) else np.nan,
                "ev": a.mean()}


def run_grid(frame, variants, config, calendar, trade_sink=None):
    cfg, study = config["path_study"], config["backtest"]["study"]
    rows, winners, selected_trades = [], {}, []
    for split, lower, upper in (("train", study["train_start"], study["train_end"]),
                                ("oos", study["test_start"], frame.index[-1].date().isoformat())):
        # Quotes in the training engine physically end at its cutoff.
        data = frame.loc[:upper]
        market = PathMarket(data, cfg, study["annual_rate"], calendar)
        for branch, events in variants.items():
            level = 2 if branch == "L2" else 3
            eligible = [e for e in events if e["level"] == level and lower <= e["date"] <= upper]
            stream = clustered_stream(data.index, eligible, study["cluster_gap"])
            best = None
            for rule in rules(level, cfg["grid"]):
                for iv in cfg["grid"]["iv_factors"]:
                    trades, pending, unavailable = market.trades(stream, level, rule, iv)
                    if trade_sink:
                        trade_sink(split, branch, rule, iv, trades)
                    overall = score(trades)
                    rank = (overall["ev"], overall["win"])
                    if split == "train" and iv == cfg["primary_iv"] and overall["n"] and (best is None or rank > best):
                        winners[branch] = asdict(rule)
                        best = rank
                    unknown = sum(t["event_group"] == "财报覆盖未知" for t in trades)
                    for event_set, stats in (("all", overall), ("clean", score([t for t in trades if t["event_group"] == "无事件"]))):
                        rows.append(dict(split=split, branch=branch, iv=iv, **asdict(rule), sample=event_set,
                                         open_n=pending, unavailable_n=unavailable, unknown_n=unknown, **stats))
            if branch in winners:
                trades, _, _ = market.trades(stream, level, Rule(**winners[branch]), cfg["primary_iv"])
                selected_trades.extend(dict(split=split, branch=branch, **t) for t in trades)
        market.tape.cache_clear()
    return pd.DataFrame(rows), winners, selected_trades
