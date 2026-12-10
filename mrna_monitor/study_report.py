import numpy as np
import pandas as pd

from .study import (
    benchmark,
    build_trades,
    matched_percentiles,
    option_stats,
    option_trade,
)


def fmt(value, percent=False):
    if not np.isfinite(value):
        return "—"
    return f"{value:.1%}" if percent else f"{value:.2f}"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def write_study(frame, events, config):
    cfg = config["backtest"]["study"]
    trades, holds = build_trades(frame, events, cfg)
    lines = ["## 固定持有基准（保留原分层抽样）", "",
             "本节为簇首、固定入场 IV、不扣成本的历史参照；模拟盘按上文逐日净成本规则估值。", ""]
    ivs = (np.log(frame.Close).diff().rolling(cfg["volatility_window"]).std()
           * np.sqrt(cfg["annual_sessions"]) * cfg["iv_multiplier"])
    option_baselines = []
    for level in cfg["holds"]:
        pool = np.array([option_trade(frame, i, level, iv, cfg)["roi"] for i, iv in enumerate(ivs)])
        for group in ("全部", "上方", "下方"):
            matched = [t for t in trades if t["level"] == level and np.isfinite(t["roi"])
                       and (group == "全部" or t["group"] == group)]
            # Identical cohorts should get identical simulation results.
            percentiles = matched_percentiles(frame, matched, pool, "roi", cfg["simulations"],
                                              np.random.default_rng(cfg["seed"])) if matched else (np.nan, np.nan)
            n, win, ratio = option_stats(matched)
            option_baselines.append([level, group, n, fmt(win, True), fmt(ratio),
                                     *[fmt(x, True) for x in percentiles]])
    lines += table(["等级", "SMA200", "已到期簇", "期权胜率", "盈亏比", "胜率分位", "平均权利金收益分位"], option_baselines)
    lines += ["## 正股方向与同期随机基准", "",
              (f"同等级相邻事件间隔 ≤ {cfg['cluster_gap']} 个交易日即并簇（可链式延伸）。"
              "每簇只在首日收盘计一次，多代码同时命中仍计一次。不同簇的持有期可能重叠。"), "",
              (f"随机基准按相同入场年份和 SMA200 分组保持样本数，每轮组内不放回抽取有完整持有期的交易日，"
              f"重复 {cfg['simulations']} 轮，种子 {cfg['seed']}。"
              "分位数分别比较方向胜率和平均方向收益，同值计半。正股收益为零不计胜。"), ""]
    aggregates = []
    for level, windows in cfg["holds"].items():
        for n in windows:
            subset = [r for r in holds if r["level"] == level and r["n"] == n]
            for group in ["全部", "上方", "下方", *sorted({r["group"] for r in subset} - {"上方", "下方"})]:
                matched = [r for r in subset if group == "全部" or r["group"] == group]
                complete = [r for r in matched if np.isfinite(r["directional"])]
                stats = [np.nan] * 6
                if complete:
                    gain = np.array([r["directional"] for r in complete])
                    stats = [(gain > 0).mean(), gain.mean(), np.median([r["mae"] for r in complete]),
                             np.median([r["mfe"] for r in complete]),
                             *benchmark(frame, complete, cfg, np.random.default_rng(cfg["seed"]))]
                _, ow, op = option_stats(complete, "option_roi")
                aggregates.append([level, group, n, len(matched), len(complete), *[fmt(v, True) for v in stats],
                                   fmt(ow, True), fmt(op)])
    lines += table(["等级", "SMA200", "持有交易日", "独立簇数", "完整样本", "胜率", "平均方向收益",
                    "MAE中位数", "MFE中位数", "胜率分位", "收益分位", "持有期期权胜率", "持有期期权盈亏比"], aggregates)
    lines += ["## 每簇正股和持有期期权结果", "",
              ("L2 方向收益取正股收益的相反数，L3 取原值。MAE/MFE 均显示为非负幅度，分别取持有窗口内最不利/最有利的高低价，"
              "不含入场日。未走完整个持有期显示 —。期权列以美元计，每份合约 100 股，若期权先到期，之后持有现金。"), ""]
    lines += table(["簇首日", "级别", "代码", "簇内事件日", "SMA200", "持有交易日", "标的收益", "方向收益", "MAE", "MFE", "期权估算盈亏 $"],
                   [[r["date"], r["level"], r["codes"], r["hits"], r["group"], r["n"],
                     *[fmt(r[k], True) for k in ("ret", "directional", "mae", "mfe")], fmt(r["option_pnl"])] for r in holds])
    lines += ["## 每簇期权理论估值（持有至到期）", "",
              (f"入场 IV = 最近 {cfg['volatility_window']} 个收盘对数收益样本标准差 × √{cfg['annual_sessions']} × {cfg['iv_multiplier']}。"
              f"Black–Scholes 欧式模型，年化无风险利率 {cfg['annual_rate']:.1%}，股息率 0；"
              "按入场 delta 反解连续行权价。持有期内固定入场 IV，到期取到期日或此前最后交易日收盘的内在价值。"
              "假设能按信号收盘价与理论权利金成交，不含点差、交易费、提前行权或实际期权报价。"), ""]
    opts = cfg["options"]
    lines += [(f"L2 买入 {opts['L2']['days']} 自然日 put，delta −{opts['L2']['abs_delta']}；"
              f"L3 买入 {opts['L3']['days']} 自然日 call，delta +{opts['L3']['abs_delta']}。"), ""]
    lines += table(["簇首日", "等级", "股价", "IV", "行权价", "理论权利金/股", "理论到期日", "结算交易日", "每合约盈亏 $", "收益率"],
                   [[t["date"], t["level"], fmt(t["spot"]), fmt(t["iv"], True), fmt(t["strike"]),
                     fmt(t["premium"]), t["expiry"].date(), t["settlement"].date() if pd.notna(t["settlement"]) else "—",
                     fmt(t["pnl"]), fmt(t["roi"], True)] for t in trades])
    return lines
