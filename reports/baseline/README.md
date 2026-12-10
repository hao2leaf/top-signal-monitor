# MRNA Baseline 回测结果索引

**冻结到 2026-12-09。** 现行 a+d+e 在 1,744 个收盘产生 56 个 L2 提醒日、20 个 L3 候选。单腿 call 接受 13 个候选、买入 26 张合约，期末全部平仓，模型净赚 **$21,989.71**。2026-08-07 一笔贡献 **$16,663.10，占全期净利润 75.78%**。下一位维护者可直接读取包含每个候选、两张合约和各组汇总的 [JSON 快照](2026-12-09.json)，或打开[带 L2、L3 和开平仓点的交互 K 线](../l2_combined/kline/signals.html)。

## 单腿 call 的可复用基准值

按原始 L3 收盘日归段。一笔信号的盈亏等于首仓与补仓净盈亏之和。胜率分母是实际入场信号数。累计投入为所有已买期权的权利金及开仓滑点之和。剔除某笔或某簇时，同时剔除其成本与盈亏，以剩余投入重算收益率。美元盈亏已计双边滑点。

| 样本 | 候选 / 入场 / 合约 | 盈利笔数 / 胜率 | 累计投入 | 净盈亏 | 投入收益率 |
|---|---:|---:|---:|---:|---:|
| 全期 | 20 / 13 / 26 | 8 / 61.54% | $24,004.72 | +$21,989.71 | +91.61% |
| 训练期 2020–2022 | 7 / 6 / 12 | 3 / 50.00% | $15,651.79 | +$1,260.47 | +8.05% |
| 样本外 2023-01-01 至 2026-12-09 | 13 / 7 / 14 | 5 / 71.43% | $8,352.93 | +$20,729.24 | +248.17% |
| 全期剔除 2026-08-07 单笔 | 19 / 12 / 24 | 7 / 58.33% | $23,293.71 | +$5,326.61 | +22.87% |
| 全期剔除 8 月跳空整簇 | 17 / 11 / 22 | 7 / 63.64% | $22,278.24 | +$5,637.93 | +25.31% |
| 样本外剔除 2026-08-07 单笔 | 12 / 6 / 12 | 4 / 66.67% | $7,641.92 | +$4,066.14 | +53.21% |
| 样本外剔除 8 月跳空整簇 | 10 / 5 / 10 | 4 / 80.00% | $6,626.45 | +$4,377.46 | +66.06% |

跳空发生在 **2026-08-19**。所属簇有 07-17、07-24、08-07 三个候选，其中 07-17 的组合亏 $311.32，07-24 被冷却规则跳过。因此剔除整簇后的净盈亏比仅剔除 08-07 高 $311.32。全期按已实现盈亏计算的最大回撤为 $2,323.04，按日盯市为 $6,327.27。这些数字是历史期权模型估算。截至交接日，2026 年这段历史已经用于研究。[两腿逐笔摘要](../l2_combined/l3_calls/README.md) · [分段与回撤原表](../split_metrics.csv)

## 按问题找数据

| 想核实什么 | 文件与用途 |
|---|---|
| 价格、样本区间和模型 | [OHLCV 快照](../l2_diagnostics/prices.csv.gz) 含 2018-12-07 至 2026-12-09 的 2,012 根日线，2020 年前的数据用于指标热身。线上牛市价差的训练结束日为 2022-12-31。[冻结模型](../trained_paths.json) |
| 20 个候选中哪 7 个跳过，为什么 | [单腿候选决策](../l2_combined/l3_calls/l3_timed_signals.csv)，一行一个 `signal`，保留 `cluster`、`codes`、`accepted`、`action`、预计开仓日和首次可再入场日。 |
| 每张期权何时买卖、为什么平仓 | [26 张合约的完整账本](../l2_combined/l3_calls/l3_timed_legs.csv)，按 `signal + leg` 唯一。`debit` 为每股含滑点成本，`pnl_usd` 为每张合约的美元净盈亏。 |
| 某天是否有 L2/L3、卡在哪一条 | [逐交易日阻断](../l2_l3_variants/blocker_attribution.csv) 和 [56 个 L2 事件](../l2_l3_variants/l2_events.csv)。694 个满足调查门槛的日期中，内部级别不足为首个阻断 478 天、唯一阻断 163 天。 |
| 新旧信号差在哪、能否改用 V3 | [a+d+e 上线比较](../l2_combined/README.md) 按 2020–2022 训练、2024 起验证，2023 承接状态。[V1–V7 研究](../l2_l3_variants/README.md) 的样本外自 2023 起。独立配置 V3 的样本外择时百分位为 84.78，Baseline 为 82.72。剔除跳空整簇后，模型净盈亏分别为 +$926.21 和 +$5,637.93。V3 训练期仅两笔入场。 |
| 期权收益如何形成 | [收益诊断](../baseline_return_diagnosis.md)、[逐张诊断](../baseline_trade_diagnostics.csv)、[收益归因](../pnl_attribution.csv)。全期有 5 张合约在正股上涨时仍亏损，合计 −$1,384.98。 |
| 替代补仓与止损是否稳健 | [A1/A2 对照](../a_vs_baseline_robustness.md)、[逐信号差额](../per_signal_diff.csv)、[配对 bootstrap](../bootstrap_results.csv)。A1 相对 Baseline 的净盈亏差约 +$401.97，95% 区间为 −$314.27 至 +$1,520.19。 |
| 哪些是早期对照 | [早期 11 笔账本](../l3_timed_calls.md)、[不补仓研究](../l3_open_exits.md)、[按亏损补仓研究](../l3_cluster_calls.md) 和 [A/B/C/D 交易结构研究](../variants/README.md) 都单列留档。当前 Baseline 的 13 笔交易以本页链接的子目录账本为准。 |

## JSON 字段和复算

`summary` 含上表七种样本。`signals` 按 L3 收盘日排序，每个原始候选占一项，`base`、`addon` 分别对应一张信号仓和一张补仓。跳过的候选保留原因，投入与盈亏为零，`roi` 和两个合约字段为 `null`。`paper_spread_recorded` 和 `paper_gate` 来自线上规则的历史模拟。`call_entered` 和 `call_decision` 来自单腿账本。两个账本可以分别筛选。

日期为美股交易日。`close`、`strike` 以美元/股表示，`capital_usd` 和 `net_pnl_usd` 以美元表示，`roi`、`win_rate` 是小数比例。JSON 保留计算精度，正文四舍五入至美分或百分比小数点后两位。`source_files` 列出六份输入和 SHA-256。文本文件统一以 LF 核对，压缩行情按原字节核对。

在仓库根目录运行以下命令即可检查当前归档，使用 Python 标准库，无需行情网络或推送密钥。[导出脚本](../../scripts/export_baseline.py) · [从日线独立重跑的命令](../../BASELINE_HANDOFF.md#3-接手续跑与复算)

```powershell
python scripts/export_baseline.py
```

```python
import json
from pathlib import Path

snapshot = json.loads(Path("reports/baseline/2026-12-09.json").read_text(encoding="utf-8"))
print(snapshot["summary"]["full"])
for signal in snapshot["signals"]:
    if signal["call_entered"]:
        print(signal["date"], signal["base"]["entry"], signal["addon"]["exit"], signal["net_pnl_usd"])
```
