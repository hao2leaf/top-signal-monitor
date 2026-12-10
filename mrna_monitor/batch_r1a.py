"""Run an offline R1a study from a registry; publish one verified cache per instrument."""

import argparse
import hashlib
import json
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import load_config
from .indicators import add_indicators, mark_weekly_final_sessions
from .path_options import add_path_features
from .r1a_analysis import (
    DECISION_COLUMNS,
    GROUP_COLUMNS,
    LEG_COLUMNS,
    iso,
    option_sensitivity,
    options,
    signals,
    timing,
)
from .r1a_prices import download_us, load_bars
from .r1a_reports import write_asset, write_chart, write_summary

REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "research/r1a_assets.json"
CONFIG = REPO / "config.yaml"
SIGNAL_FIELDS = {
    "date": "信号日",
    "level": "级别",
    "codes": "代码",
    "cluster": "簇首日",
    "head": "是否簇首",
    "screen": "L2通知筛选",
    "swing": "波段",
    "close": "收盘",
    "high": "最高",
    "low": "最低",
    "drawdown": "距60日最高回撤(%)",
    "parent_l2": "最近内部L2",
    "invalid": "L2失效日",
    "cleared": "L3后首次收盘破信号低点日",
    "follow5": "5日收盘涨跌(%)",
    "follow10": "10日收盘涨跌(%)",
    "follow15": "15日收盘涨跌(%)",
}


def hash_file(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint():
    base = REPO / "mrna_monitor"
    modules = (
        "batch_r1a",
        "r1a_analysis",
        "r1a_prices",
        "r1a_reports",
        "round_calls",
        "config",
        "indicators",
        "signals",
        "state",
        "l3_policy",
        "l3_rules",
        "call_addon",
        "cluster_calls",
        "timed_calls",
        "path_options",
        "runtime",
        "study",
    )
    files = [*(base / (m + ".py") for m in modules), base / "r1a_chart.html", CONFIG]
    environment = {
        p: version(p)
        for p in (
            "pandas",
            "numpy",
            "scipy",
            "pandas-market-calendars",
            "exchange-calendars",
            "plotly",
            "tzdata",
        )
    }
    return {"实现": {p.name: hash_file(p) for p in files}, "依赖": environment}


def cache_hit(folder, signature):
    target = folder / "结果.json"
    if target.exists():
        previous = json.loads(target.read_text(encoding="utf8"))
        if (
            previous.get("指纹") == signature
            and all(
                (folder / name).is_file() and hash_file(folder / name) == digest
                for name, digest in previous.get("输出校验", {}).items()
            )
            and previous.get("输出校验")
        ):
            return previous
    return None


def csv_file(path, frame):
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
        date_format="%Y-%m-%d",
        lineterminator="\n",
    )


def publish_mrna_entries(folder):
    reports = folder.parent / "reports"
    reports.mkdir(exist_ok=True)
    markdown = (folder / "回测与逐笔交易.md").read_text(encoding="utf8")
    markdown = re.sub(r"\]\((?!https?://)([^)]+)\)", r"](../R1a回测/\1)", markdown)
    chart = (
        '<!doctype html><meta charset="utf-8"><title>MRNA R1a 日 K 线</title>'
        '<a href="../R1a回测/K线回测.html">打开日 K 线与逐笔成交</a>'
        '<script>location.replace("../R1a回测/K线回测.html"+location.search+location.hash)</script>\n'
    )
    for name, contents in (
        ("backtest_report.md", markdown),
        ("mrna_signals.html", chart),
    ):
        path = reports / name
        if not path.exists() or path.read_text(encoding="utf8") != contents:
            with TemporaryDirectory(dir=reports) as tmp:
                stage = Path(tmp) / name
                stage.write_text(contents, encoding="utf8")
                os.replace(stage, path)


def run_asset(job):
    symbol, spec, project, end, code, force, refresh = job
    name, _, filename, exchange, start = spec
    folder = project / "R1a回测"
    prices = project / filename
    us = exchange == "NYSE"
    if (refresh or not prices.exists()) and us:
        download_us(symbol, prices, end)
    signature = hashlib.sha256(
        json.dumps(
            [code, spec, symbol, end, hash_file(prices)],
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    cached = None if force else cache_hit(folder, signature)
    if cached:
        return folder, cached, "缓存命中"
    cfg = load_config(str(CONFIG))
    if (
        cfg.get("level_reset_below_sma200") is not True
        or cfg.get("l3_alert_mode") != "cluster_or_fill"
    ):
        raise ValueError("R1a reset and cluster_or_fill required in config.yaml")
    cfg["symbol"] = symbol
    cfg["market"]["calendar"] = exchange
    cfg["path_study"].update(historical=True, require_positive_slope=False)
    logging.getLogger().setLevel(logging.WARNING)
    bars, schedule = load_bars(prices, exchange, end)
    full = add_path_features(
        mark_weekly_final_sessions(add_indicators(bars, cfg), schedule), cfg
    )
    frame = full.loc[start:]
    if frame.empty:
        raise ValueError(f"{symbol}: no evaluation bars after {start}")
    events, _ = signals(frame, cfg)
    stats, details, trim = timing(
        frame, events, cfg["thresholds"]["confirmation"]["min_high60_drawdown"]
    )
    details.insert(1, "信号收盘", [e["close"] for e in events if e["level"] == 3])
    groups, legs, audit = options(full, events, cfg) if us else ([], [], [])
    if us:
        trim += option_sensitivity(groups, legs)
    source_note = "Yahoo Finance 常规交易时段 OHLCV，按下载快照中的拆股股数口径。"
    if not us:
        source_note = "沿用项目中的东方财富港股不复权日线和 HKEX 交易日历。"
    if symbol == "SNDK":
        source_note += (
            "本样本从 2025-02-24 分拆上市后的常规交易开始，SMA200 需要积累 200 根日线。"
        )
    counts = {
        "L2": sum(e["level"] == 2 for e in events),
        "L2筛选": sum(e["screen"] is True for e in events),
        "L3": sum(e["level"] == 3 for e in events),
        "L3簇": sum(e["level"] == 3 and e["head"] for e in events),
        "开仓": sum(bool(g["首仓买入日"]) for g in groups),
        "换入": sum(
            bool(g["首仓买入日"]) and g["入场性质"] == "轮内换入" for g in groups
        ),
    }
    r = {
        "标的": symbol,
        "名称": name,
        "期权": us,
        "币种": "USD" if us else "HKD",
        "行情首日": iso(bars.index[0]),
        "首日": iso(frame.index[0]),
        "末日": iso(frame.index[-1]),
        "交易日": len(frame),
        "计数": counts,
        "择时": stats,
        "剔除": trim,
        "行情说明": source_note,
        "行情文件": filename,
        "行情SHA256": hash_file(prices),
        "指纹": signature,
        "依赖": code["依赖"],
    }
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        signal_table = pd.DataFrame(events, columns=SIGNAL_FIELDS).rename(
            columns=SIGNAL_FIELDS
        )
        csv_file(temp / "收盘信号.csv", signal_table)
        csv_file(temp / "L3择时明细.csv", details)
        csv_file(temp / "择时统计.csv", pd.DataFrame(stats))
        csv_file(temp / "盈利剔除.csv", pd.DataFrame(trim))
        if us:
            for title, rows, cols in (
                ("交易组", groups, GROUP_COLUMNS),
                ("逐张成交", legs, LEG_COLUMNS),
                ("新信号决策", audit, DECISION_COLUMNS),
            ):
                csv_file(temp / (title + ".csv"), pd.DataFrame(rows, columns=cols))
        write_asset(temp / "回测与逐笔交易.md", r, groups, legs, audit, details)
        write_chart(
            temp / "K线回测.html",
            f"{name}（{symbol}）",
            r["币种"],
            frame,
            events,
            audit,
            legs,
        )
        r["输出校验"] = {p.name: hash_file(p) for p in sorted(temp.iterdir())}
        (temp / "结果.json").write_text(
            json.dumps(r, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )
        for name in [*r["输出校验"], "结果.json"]:
            os.replace(temp / name, folder / name)
    return folder, r, "已重算"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=REPO.parent)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument(
        "--symbols", nargs="+", help="e.g. MRNA OKTA, default: entire registry"
    )
    parser.add_argument("--us-end", default="2026-12-09")
    parser.add_argument("--hk-end", default="2026-12-10")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--refresh-prices",
        action="store_true",
        help="Download fresh US OHLCV; Hong Kong uses its local snapshot",
    )
    args = parser.parse_args()
    assets = json.loads(args.registry.read_text(encoding="utf8"))
    symbols = list(dict.fromkeys(s.upper() for s in (args.symbols or assets)))
    if set(symbols) - assets.keys() or args.jobs < 1:
        parser.error("Unknown symbol or invalid worker count")
    code = fingerprint()
    jobs = []
    for s in symbols:
        spec = assets[s]
        project = args.workspace.resolve() / spec[1]
        if (
            s == "MRNA"
            and not project.exists()
            and args.workspace.resolve() == REPO.parent
        ):
            project = REPO
        jobs.append(
            (
                s,
                spec,
                project,
                args.hk_end if spec[3] == "HKEX" else args.us_end,
                code,
                args.force,
                args.refresh_prices,
            )
        )
    output = []

    def collect(results):
        for folder, r, state in results:
            if r["标的"] == "MRNA":
                publish_mrna_entries(folder)
            output.append((folder, r))
            print(
                f"{r['标的']} {state} L2={r['计数']['L2']} L3={r['计数']['L3']} 首仓={r['计数']['开仓']} 换入={r['计数']['换入']}",
                flush=True,
            )

    if len(jobs) == 1 or args.jobs == 1:
        collect(map(run_asset, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), args.jobs)) as pool:
            collect(pool.map(run_asset, jobs))
    if set(symbols) == set(assets):
        write_summary(args.workspace.resolve() / "R1a批量回测", output)


if __name__ == "__main__":
    main()
