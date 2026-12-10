import csv
import gzip
from dataclasses import asdict
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from .earnings import EventCalendar, earnings_dates, verified_release_dates
from .heartbeat import write_json
from .paper import paper_lines, save_paper_report
from .path_grid import run_grid
from .state import load_state
from .study_report import fmt, table

RULE_KEYS = ["kind", "dte", "delta", "tp", "sl", "hold"]
GROUP_KEYS = ["split", "branch", "sample", "iv"]
TRADE_KEYS = ["entry", "exit", "cluster", "roi", "pnl", "debit", "strikes", "age", "reason",
              "expiry", "cap", "events", "event_group", "fills"]


def neighbors(grid, cfg):
    tolerances = cfg["neighbor_tolerance"]
    tol = np.array([tolerances[k] for k in ("win_rate", "payoff_ratio", "ev")])
    grid["neighbors"] = 0
    grid["close_fraction"] = np.nan
    grid["stable"] = False
    for _, group in grid.groupby(GROUP_KEYS + ["kind", "tp", "sl"], sort=False):
        dims = ["dte", "delta", "hold"]
        axes = [sorted(group[k].unique()) for k in dims]
        points = {}
        for row in group.itertuples():
            pos = tuple(axis.index(getattr(row, k)) for axis, k in zip(axes, dims))
            points[pos] = (row.Index, np.array([row.win, row.ratio, row.ev]))
        for pos, (idx, values) in points.items():
            if not np.isfinite(values).all():
                continue
            results = []
            for dim, step in product(range(3), (-1, 1)):
                nxt = list(pos)
                nxt[dim] += step
                other = points.get(tuple(nxt))
                if other and np.isfinite(other[1]).all():
                    results.append(bool((np.abs(values - other[1]) <= tol).all()))
            if results:
                share = np.mean(results)
                grid.loc[idx, ["neighbors", "close_fraction", "stable"]] = [len(results), share, share >= .5]
    return grid


def heatmaps(grid, target):
    metrics = [("win", "Win rate", "viridis"), ("ratio", "Mean win / mean loss", "magma"),
               ("ev", "Net return per premium", "RdBu_r")]
    ev = max(.1, grid.ev.abs().quantile(.98))
    limits = {"win": (0, 1), "ratio": (0, max(1., grid.ratio.quantile(.98))), "ev": (-ev, ev)}
    with PdfPages(target) as pdf:
        for key, data in grid.groupby(GROUP_KEYS, sort=False):
            split, branch, sample, iv = key
            data = data.copy()
            data["instrument"] = [f"{k} {d}d {v:.2f}" for k, d, v in zip(data.kind, data.dte, data.delta)]
            data["exit"] = data.tp + "/" + data.sl + "/" + data.hold.astype(str)
            rows, cols = list(data.instrument.unique()), list(data.exit.unique())
            def matrix(metric, data=data, rows=rows, cols=cols):
                return data.pivot(index="instrument", columns="exit", values=metric).loc[rows, cols].to_numpy()
            y, x = np.where(matrix("stable"))
            fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
            fig.subplots_adjust(left=.13, right=.96, top=.91, bottom=.16, hspace=.27)
            fig.suptitle(f"MRNA  |  {split.upper()}  |  {branch}  |  {sample}  |  IV x{iv:g}\n"
                         "dot = close to at least half of comparable neighbors; grey = undefined")
            for ax, (metric, title, cmap) in zip(axes, metrics):
                colors = plt.get_cmap(cmap).with_extremes(bad="#d4d4d4")
                img = ax.imshow(matrix(metric), aspect="auto", cmap=colors, interpolation="nearest",
                                vmin=limits[metric][0], vmax=limits[metric][1])
                ax.scatter(x, y, s=7, c="white", edgecolors="black", linewidths=.4)
                ax.set_yticks(range(len(rows)), rows, fontsize=7)
                ax.set_title(title, loc="left", fontsize=10)
                fig.colorbar(img, ax=ax, shrink=.75)
            axes[-1].set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=7)
            pdf.savefig(fig)
            plt.close(fig)


def make_path_report(frame, variants, config, directory):
    cfg, study = config["path_study"], config["backtest"]["study"]
    directory.mkdir(parents=True, exist_ok=True)
    _, releases = earnings_dates(config["symbol"])
    verified = verified_release_dates(config)
    calendar = EventCalendar(cfg, releases + verified)
    if verified:
        (directory / "MRNA_earnings.csv").write_bytes(Path(cfg["verified_earnings_csv"]).read_bytes())
    with gzip.open(directory / "path_trades.csv.gz", "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "branch", "iv", *RULE_KEYS, *TRADE_KEYS])
        writer.writeheader()
        def save_trades(split, branch, rule, iv, trades):
            meta = dict(split=split, branch=branch, iv=iv, **asdict(rule))
            writer.writerows(dict(meta, **t) for t in trades)
        grid, winners, selected = run_grid(frame, variants, config, calendar, save_trades)
    grid = neighbors(grid, cfg)
    grid.to_csv(directory / "path_grid.csv", index=False, encoding="utf-8-sig", float_format="%.8g")
    heatmaps(grid, directory / "path_heatmaps.pdf")
    model = {"rules": winners, "train_end": study["train_end"], "iv": cfg["primary_iv"], "rate": study["annual_rate"],
                 "pricing": {key: cfg[key] for key in ["slip_fraction", "slip_min"]}}
    model["pricing"]["grid"] = {k: cfg["grid"][k] for k in ("bear_short_delta", "bull_short_otm")}
    write_json(directory / "trained_paths.json", model)
    lines = Path(__file__).with_name("path_protocol.md").read_text(encoding="utf8").strip().splitlines() + [""]
    lines += ["## 训练选定的参数与历史样本外验收", "",
              "斜率为当日 SMA200 与 20 个交易日前之差除以 20；门槛严格大于零。两种 L3 均须收盘严格高于 SMA200。", ""]
    rules_rows, results, sensitivity = [], [], []
    for branch in variants:
        chosen = winners.get(branch)
        if not chosen:
            rules_rows.append([branch, "无成熟训练交易", "—", "—", "—", "—", "—"])
            continue
        rules_rows.append([branch, *[chosen[k] for k in RULE_KEYS]])
        matched = grid[grid.branch == branch]
        for key, value in chosen.items():
            matched = matched[matched[key] == value]
        cutoff = cfg["success"]
        for (split, iv), group in matched.groupby(["split", "iv"], sort=False):
            all_, clean = (group[group["sample"] == key].iloc[0] for key in ("all", "clean"))
            verdict = "训练"
            if split == "oos":
                checks = [all_.ev > cutoff["min_ev_exclusive"] if pd.notna(all_.ev) else None,
                          all_.win >= cutoff["min_oos_win"] if pd.notna(all_.win) else None,
                          all_.ratio >= cutoff["min_oos_ratio"] if pd.notna(all_.ratio) else None,
                          clean.ev > cutoff["min_clean_ev_exclusive"] if pd.notna(clean.ev) and not all_.unknown_n else None]
                verdict = "未达标" if False in checks else "无法验证" if None in checks else "达标"
            for row, tag in [(all_, "含事件"), (clean, "剔除事件")]:
                values = [branch, split, iv, tag, row.n, fmt(row.win, True), fmt(row.ratio), fmt(row.ev, True),
                          fmt(row.close_fraction, True), verdict]
                sensitivity.append(values)
                if iv == cfg["primary_iv"]:
                    results.append(values)
    headers = ["观察线", "区间", "IV倍数", "样本", "已平仓", "胜率", "盈亏比", "单位净权利金期望", "接近邻点比例", "联合标准"]
    lines += table(["观察线", "结构", "自然日DTE", "买腿绝对delta", "止盈", "止损", "时间止损交易日"], rules_rows)
    lines += table(headers, results)
    lines += ["### 波动率敏感性（沿用每条线同一组训练参数）", ""] + table(headers, sensitivity)
    lines += ["## 完整网格与相邻参数", "",
              (f"全表 {len(grid):,} 行（含两段和两种事件口径）。热力图每页是一组区间、方向、斜率、IV 与事件口径；"
              "行是合约结构，到期与 delta，列是止盈/止损/时间止损。灰格为未定义。色轴截到全表的 98% 分位，精确值见 CSV。"), "",
              ("若 0.50 delta 买腿行权价已达到或超过 130% 卖腿，当天无法按定义开牛市价差；"
              "计入 CSV 的 unavailable_n，不改变行权价或计入收益。"), "",
              ("相邻指同结构、同止盈止损，只在到期、delta 或时间止损上移动一档。"
              "若胜率差 ≤10 个百分点、盈亏比差 ≤0.50、期望差 ≤0.15，计为接近；至少半数可比邻点接近时在图中打点。"
              "没有可比邻点不作稳健判断。这是描述性标记。"), "",
              ("[全网格热力图 PDF](path_heatmaps.pdf) · [网格数值 CSV](path_grid.csv) · "
              "[每个组合逐笔记录 CSV.gz](path_trades.csv.gz) · [已冻结参数](trained_paths.json)"), "",
              "### 财报与其他事件", "",
              (f"yfinance 返回 {len(releases)} 个有已报告 EPS 的财报日，公司季度业绩新闻稿核实 {len(verified)} 个，"
              f"配置额外补充 {len(cfg['earnings_overrides'])} 个。已按日期去重。"
              "每个持仓涉及的自然季度必须至少有一条已知财报记录，才将无匹配日期的交易列为无事件。"
              "其余标记覆盖未知，只纳入含事件样本。此完整性检查不能识别供应商漏掉的临时披露。"), "",
              *(["核实日期及 SEC 公告链接见 [季度业绩来源表](MRNA_earnings.csv)。", ""] if verified else []),
              "纳入的财报日期：" + ("、".join(calendar.earnings) or "未知"), "",
              "其他事件：" + "、".join(map(str, cfg["fixed_events"] + cfg["additional_events"])), "",
              "### 冻结参数逐笔结果（主 IV）", ""]
    lines += table(["观察线", "区间", "信号日", "簇首", "平仓日", "有效到期日", "交易日", "时间上限", "平仓原因",
                    "收益率", "净盈亏 $", "事件标记"],
                   [[t["branch"], t["split"], t["entry"], t["cluster"], t["exit"], t["expiry"], t["age"],
                     t["cap"], t["reason"], fmt(t["roi"], True), fmt(t["pnl"]), t["events"] or t["event_group"]] for t in selected])
    state = load_state(config["state"]["path"])
    lines += paper_lines(state)
    lines += ["[最新收盘模拟盘账本](paper.md)", ""]
    save_paper_report(state, directory / "paper.md")
    return lines
