"""Independently recompute forward windows, controls and cash totals from exported bars and fills."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import pandas as pd


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def same(actual, expected):
    if expected is None:
        assert actual in (None, ""), actual
    else:
        assert math.isclose(float(actual), expected, rel_tol=2e-7, abs_tol=2e-6), (
            actual,
            expected,
        )


def med(values):
    return median(values) if values else None


def verify(folder, spec):
    out = folder / "R1a回测"
    r = json.loads((out / "结果.json").read_text(encoding="utf8"))
    for name, digest in r["输出校验"].items():
        content = (out / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == digest, name
    prices = (folder / spec[2]).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(prices).hexdigest() == r["行情SHA256"]
    bars = [b for b in rows(folder / spec[2]) if b["Date"] <= r["末日"]]
    date = [b["Date"] for b in bars]
    pos = {d: i for i, d in enumerate(date)}
    closes = [float(b["Close"]) for b in bars]
    highs = [float(b["High"]) for b in bars]
    events = rows(out / "收盘信号.csv")
    details = rows(out / "L3择时明细.csv")
    e = {x["信号日"] for x in events if x["级别"] == "3"}
    assert e == {x["L3信号日"] for x in details} and len(e) == r["计数"]["L3"]
    begin = pos[r["首日"]]
    for w, stat in zip((5, 10, 15), r["择时"], strict=True):
        ordinary = []
        year = defaultdict(list)
        peaks = []
        diffs = []
        heads = []
        f = {
            i: 100 * (max(highs[i + 1 : i + w + 1]) / closes[i] - 1)
            for i in range(begin, len(bars) - w)
        }
        for i, v in f.items():
            if date[i] in e or i < 199:
                continue
            ordinary.append(v)
            top = max(highs[i - 59 : i + 1])
            if (
                closes[i] > sum(closes[i - 199 : i + 1]) / 200
                and (top - closes[i]) / top >= 0.15
            ):
                year[date[i][:4]].append(v)
        for z in details:
            d = z["L3信号日"]
            i = pos[d]
            v = f.get(i)
            same(z[f"{w}日最高涨幅(%)"], v)
            controls = year[d[:4]]
            assert int(z[f"{w}日同年同条件对照日数"]) == len(controls)
            if v is not None:
                peaks.append(v)
                if d == z["簇首日"]:
                    heads.append(v)
                if controls:
                    diffs.append(v - median(controls))
        assert len(peaks) == stat["完整信号"] and len(diffs) == stat["可匹配信号"]
        for key, vals in (
            ("信号中位(%)", peaks),
            ("普通日中位(%)", ordinary),
            ("簇首中位(%)", heads),
            ("匹配超额中位(pp)", diffs),
        ):
            same(stat[key], med(vals))
    for z in details:
        i = pos[z["L3信号日"]]
        assert z["正股买入日"] == (date[i + 1] if i + 1 < len(date) else "")
        assert z["正股第15日卖出日"] == (date[i + 15] if i + 15 < len(date) else "")
        value = (
            100 * (closes[i + 15] / float(bars[i + 1]["Open"]) - 1)
            if i + 15 < len(date)
            else None
        )
        same(z["15日持有涨跌(%)"], value)
    for z in (z for z in r["剔除"] if z["口径"].startswith("正股")):
        col = "15日持有涨跌(%)" if "持至" in z["口径"] else z["口径"][2:] + "(%)"
        values = sorted([float(d[col]) for d in details if d[col]], reverse=True)
        skip = min(z["剔除目标"], sum(v > 0 for v in values))
        same(z["剩余收益率中位(%)"], med(values[skip:]))
    if not r["期权"]:
        assert not (out / "逐张成交.csv").exists()
        return r
    legs = rows(out / "逐张成交.csv")
    groups = rows(out / "交易组.csv")
    audit = rows(out / "新信号决策.csv")
    assert len(audit) == len(e)
    by_signal = defaultdict(list)
    rnd = defaultdict(list)
    for p in legs:
        by_signal[p["L3信号日"]].append(p)
        if p["买入日"]:
            cost = float(p["每股买入成本"]) * 100
            same(p["投入($)"], cost)
            if p["平仓日"]:
                same(p["净盈亏($)"], float(p["每股卖出净回收"]) * 100 - cost)
                if p["止盈触发收盘日"]:
                    assert pos[p["平仓日"]] == pos[p["止盈触发收盘日"]] + 1
                else:
                    assert p["平仓日"] == p["理论到期日"]
    for g in groups:
        group = by_signal[g["L3信号日"]]
        d = g["L3信号日"]
        if not g["首仓买入日"]:
            continue
        assert pos[g["首仓买入日"]] == pos[d] + 1
        expected = (
            (pd.Timestamp(g["首仓买入日"]) + pd.Timedelta(days=7)).date().isoformat()
        )
        if expected <= date[-1]:
            assert g["补仓买入日"] == next(day for day in date if day >= expected)
        if g["状态"] == "已平仓":
            same(
                g["整组净盈亏($)"],
                sum(float(p["净盈亏($)"]) for p in group if p["平仓日"]),
            )
        rnd[int(g["轮次"])].append(g)
    for no, gs in rnd.items():
        assert [g["入场性质"] for g in gs] in (["轮首"], ["轮首", "轮内换入"])
        if no > 1:
            prev = rnd[no - 1]
            assert all(x["状态"] == "已平仓" for x in prev)
            assert gs[0]["L3信号日"] >= max(
                max(x["首仓平仓日"], x["补仓平仓日"]) for x in prev
            )
        if len(gs) == 2:
            first, new = gs
            assert pos[new["L3信号日"]] >= pos[first["补仓买入日"]] + 4
            assert max(first["首仓平仓日"], first["补仓平仓日"]) > new["L3信号日"]
            if first["首仓平仓日"] > new["L3信号日"]:
                assert first["首仓平仓日"] == new["首仓买入日"]
    completed_rounds = [
        {
            "状态": "已平仓",
            "净盈亏($)": sum(float(g["整组净盈亏($)"]) for g in gs),
            "投入($)": sum(float(g["整组投入($)"]) for g in gs),
        }
        for gs in rnd.values()
        if all(g["状态"] == "已平仓" for g in gs)
    ]
    for kind, records, pnl, paid in (
        ("期权交易组", groups, "整组净盈亏($)", "整组投入($)"),
        ("完整交易轮", completed_rounds, "净盈亏($)", "投入($)"),
        ("单张期权", legs, "净盈亏($)", "投入($)"),
    ):
        closed = [x for x in records if x["状态"] == "已平仓"]
        ranked = sorted(closed, key=lambda x: -float(x[pnl]))
        for z in (z for z in r["剔除"] if z["口径"] == kind):
            n = min(z["剔除目标"], sum(float(x[pnl]) > 0 for x in ranked))
            keep = ranked[n:]
            assert z["实际剔除"] == n and z["余下笔数"] == len(keep)
            same(z["剩余净盈亏($)"], sum(float(x[pnl]) for x in keep))
            same(z["剩余投入($)"], sum(float(x[paid]) for x in keep))
    return r


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=repo.parent)
    parser.add_argument(
        "--registry", type=Path, default=repo / "research/r1a_assets.json"
    )
    parser.add_argument("--symbols", nargs="+")
    args = parser.parse_args()
    assets = json.loads(args.registry.read_text(encoding="utf8"))
    for symbol in args.symbols or assets:
        spec = assets[symbol]
        folder = args.workspace / spec[1]
        if (
            symbol == "MRNA"
            and not folder.exists()
            and args.workspace.resolve() == repo.parent
        ):
            folder = repo
        result = verify(folder, spec)
        print(f"{symbol} OK · {result['计数']['L3']} L3", flush=True)
