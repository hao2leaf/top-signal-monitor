"""Publish a stock-only signal tape and a portable daily candlestick chart."""

import csv
import json
from html import escape
from pathlib import Path


def write_history(root, symbol, bars, observations):
    dest = root / "reports" / "R2" / symbol
    dest.mkdir(parents=True, exist_ok=True)
    frame = bars.assign(ma20=bars.Close.rolling(20).mean(), ma200=bars.Close.rolling(200).mean()).loc[min(observations):max(observations)]
    dates = frame.index.strftime("%Y-%m-%d").tolist()
    markers = []
    with (dest / "signals.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["日期", "级别", "代码", "簇首日", "收盘价", "L2参考筛选", "L3前十日高于SMA20日数"])
        for i, day in enumerate(dates):
            for e in observations[day]["events"]:
                if e["kind"] not in ("L2", "L3"):
                    continue
                row = frame.iloc[i]
                codes = "+".join(e["codes"])
                writer.writerow([day, e["kind"], codes, e["cluster"], row.Close, e.get("screen", ""), e.get("above", "")])
                markers.append(dict(date=day, pos=i, level=int(e["kind"][1]), codes=codes,
                                    low=row.Low, high=row.High, cluster=e["cluster"],
                                    screen=e.get("screen"), above=e.get("above")))
    data = {"date": dates, "currency": "USD", "signals": markers}
    for key in ("Open", "High", "Low", "Close", "Volume", "ma20", "ma200"):
        data[key.lower()] = json.loads(frame[key].to_json(orient="values", double_precision=10))
    template = Path(__file__).with_name("chart.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    (dest / "K线.html").write_text(template.replace("@@TITLE@@", escape(symbol)).replace("@@DATA@@", payload), encoding="utf8")
