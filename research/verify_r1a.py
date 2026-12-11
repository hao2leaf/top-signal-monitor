"""Independently verify archived R1a forward equity windows and matched controls."""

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
    return r


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path)
    parser.add_argument(
        "--registry", type=Path, default=repo / "research/r1a_assets.json"
    )
    parser.add_argument("--symbols", nargs="+")
    args = parser.parse_args()
    assets = json.loads(args.registry.read_text(encoding="utf8"))
    for symbol in args.symbols or ["MRNA"]:
        spec = assets[symbol]
        folder = (args.workspace or repo.parent) / spec[1]
        if (
            symbol == "MRNA"
            and args.workspace is None
        ):
            folder = repo
        result = verify(folder, spec)
        print(f"{symbol} OK · {result['计数']['L3']} L3", flush=True)
