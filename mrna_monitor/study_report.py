import numpy as np
import pandas as pd

from .study import (FEATURES, benchmark, build_trades, fit_phase_rule, matched_percentiles,
                    option_stats, option_trade, phase_prediction)


def fmt(value, percent=False):
    if not np.isfinite(value):
        return "—"
    return f"{value:.1%}" if percent else f"{value:.2f}"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def write_study(frame, events, config):
    cfg = config["backtest"]["study"]
    gate = cfg["success"]
    trades, holds = build_trades(frame, events, cfg)
    end_train = pd.Timestamp(cfg["train_end"])
    def in_train(t):
        return t["date"] >= cfg["train_start"] and t["expiry"] <= end_train
    def in_test(t):
        return t["date"] >= cfg["test_start"]
    train = [t for t in trades if t["level"] == "L2" and in_train(t) and t["label_date"] <= end_train]
    rule = fit_phase_rule(train, cfg["min_leaf"])
    for t in trades:
        t["phase"] = phase_prediction(t, rule) if t["level"] == "L2" else "—"
    lines = ["# MRNA 方向观察回测", "", "## 预先固定的成功标准", "",
             f"各观察线单独判定。样本外到期期权胜率 ≥ {gate['win_rate']:.0%}，盈亏比 ≥ {gate['payoff_ratio']:.2f}；"
             f"相对训练期胜率最多下降 {gate['max_oos_win_drop'] * 100:g} 个百分点，"
             f"且盈亏比至少保留 {gate['min_oos_ratio_fraction']:.0%}。四项同时成立才算达标。",
             f"训练期 {cfg['train_start']} 至 {cfg['train_end']}，要求结算及训练标签在期内可知；"
             f"样本外自 {cfg['test_start']} 开始。2023 年不参与拟合或验收。"
             "盈亏比取等权权利金收益率的平均盈利 / 平均亏损绝对值；缺少任一侧时无法判定。未验证，仅观察。", "",
             "## 到期期权主检验", ""]
    main_rows = []
    for name, selected in [("L2 看跌", [t for t in trades if t["level"] == "L2"]),
                           ("L3 看涨", [t for t in trades if t["level"] == "L3"]),
                           ("L2 预测后期（探索）", [t for t in trades if t["phase"] == "后期"])]:
        ins = option_stats([t for t in selected if in_train(t)])
        oos = option_stats([t for t in selected if in_test(t)])
        all_stats = option_stats(selected)
        margins = np.array([oos[1] - gate["win_rate"], oos[2] - gate["payoff_ratio"],
                            oos[1] - ins[1] + gate["max_oos_win_drop"],
                            oos[2] - ins[2] * gate["min_oos_ratio_fraction"]])
        verdict = "未达标" if (margins < 0).any() else "达标" if np.isfinite(margins).all() else "无法判定"
        for segment, stats in [("样本内", ins), ("样本外", oos), ("完整历史", all_stats)]:
            main_rows.append([name, segment, stats[0], fmt(stats[1], True), fmt(stats[2]), verdict if segment == "样本外" else "—"])
    lines += table(["观察线", "区间", "到期簇数", "期权胜率", "盈亏比", "主检验"], main_rows)
    lines += ["### 到期期权对照（同年份、同 SMA200 分组的随机入场）", ""]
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
              f"同等级相邻事件间隔 ≤ {cfg['cluster_gap']} 个交易日即并簇（可链式延伸）。"
              "每簇只在首日收盘计一次，多代码同时命中仍计一次。不同簇的持有期可能重叠。", "",
              f"随机基准按相同入场年份和 SMA200 分组保持样本数，每轮组内不放回抽取有完整持有期的交易日，"
              f"重复 {cfg['simulations']} 轮，种子 {cfg['seed']}。"
              "分位数分别比较方向胜率和平均方向收益，同值计半。正股收益为零不计胜。", ""]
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
    lines += ["## L2 阶段特征与冻结规则", "",
              f"训练标签：未来 {cfg['phase_window']} 个交易日内，最低价跌幅 ≥ {cfg['late_min_decline']:.0%} 且"
              f"最高价续涨 ≤ {cfg['late_max_rise']:.0%} 定义为后期，其余为中段。标签只用于事后评分。"
              f"特征取信号收盘时，prior_l3 表示此前 {cfg['phase_window']} 个交易日内曾触发 L3（不含当天）。", "",
              f"仅在训练期 {len(train)} 个标签已成熟的簇上选择单特征单切点。试相邻特征值中点和两个方向，"
              f"每侧至少 {cfg['min_leaf']} 簇，以两类召回率均值选优，须超过 50%；并列保留首先遍历者。", ""]
    labels = {"sma50_dev": "收盘/SMA50−1", "sma200_dev": "收盘/SMA200−1", "return60": "60日涨幅",
              "rsi": "日 RSI", "volume": "量比", "prior_l3": "此前出现L3（0/1）"}
    lines += table(["候选特征", "训练中段中位数", "训练后期中位数"], [
        [labels[k], *[fmt(np.median(vals), k in FEATURES[:3]) if vals else "—"
                      for vals in ([t[k] for t in train if t["label"] == y and np.isfinite(t[k])] for y in (0, 1))]]
        for k in FEATURES])
    if rule:
        feature, cut, high = rule
        lines += [f"冻结规则：{labels[feature]} {'≥' if high else '<'} {cut:.8g} 预测为后期，其余为中段。", ""]
    else:
        lines += ["训练样本未支持符合约束的切点，样本外保留未分类。", ""]
    phase_rows = []
    for period, sample in [("训练", train), ("样本外", [t for t in trades if t["level"] == "L2" and in_test(t)])]:
        for label in ["中段", "后期", "未分类"]:
            part = [t for t in sample if t["phase"] == label]
            actual = [t["label"] for t in part if np.isfinite(t["label"])]
            n, win, ratio = option_stats(part)
            phase_rows.append([period, label, len(part), len(actual), sum(actual), n, fmt(win, True), fmt(ratio)])
    lines += table(["区间", "预测", "簇数", "标签成熟", "实际后期数", "期权已到期", "期权胜率", "盈亏比"], phase_rows)
    lines += ["## 每簇正股和持有期期权结果", "",
              "L2 方向收益取正股收益的相反数，L3 取原值。MAE/MFE 均显示为非负幅度，分别取持有窗口内最不利/最有利的高低价，"
              "不含入场日。未走完整个持有期显示 —。期权列以美元计，每份合约 100 股，若期权先到期，之后持有现金。", ""]
    lines += table(["簇首日", "级别", "代码", "簇内事件日", "SMA200", "持有交易日", "标的收益", "方向收益", "MAE", "MFE", "期权估算盈亏 $"],
                   [[r["date"], r["level"], r["codes"], r["hits"], r["group"], r["n"],
                     *[fmt(r[k], True) for k in ("ret", "directional", "mae", "mfe")], fmt(r["option_pnl"])] for r in holds])
    lines += ["## 每簇期权理论估值（持有至到期）", "",
              f"入场 IV = 最近 {cfg['volatility_window']} 个收盘对数收益样本标准差 × √{cfg['annual_sessions']} × {cfg['iv_multiplier']}。"
              f"Black–Scholes 欧式模型，年化无风险利率 {cfg['annual_rate']:.1%}，股息率 0；"
              "按入场 delta 反解连续行权价。持有期内固定入场 IV，到期取到期日或此前最后交易日收盘的内在价值。"
              "假设能按信号收盘价与理论权利金成交，不含点差、交易费、提前行权或实际期权报价。", ""]
    opts = cfg["options"]
    lines += [f"L2 买入 {opts['L2']['days']} 自然日 put，delta −{opts['L2']['abs_delta']}；"
              f"L3 买入 {opts['L3']['days']} 自然日 call，delta +{opts['L3']['abs_delta']}。", ""]
    lines += table(["簇首日", "等级", "L2阶段", "股价", "IV", "行权价", "理论权利金/股", "理论到期日", "结算交易日", "每合约盈亏 $", "收益率"],
                   [[t["date"], t["level"], t["phase"], fmt(t["spot"]), fmt(t["iv"], True), fmt(t["strike"]),
                     fmt(t["premium"]), t["expiry"].date(), t["settlement"].date() if pd.notna(t["settlement"]) else "—",
                     fmt(t["pnl"]), fmt(t["roi"], True)] for t in trades])
    return lines
