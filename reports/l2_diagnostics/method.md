# MRNA 规则核对与 L2 诊断口径

本文为 MRNA 早期 L2 诊断快照，文内「现行」指研究当时的规则。当前预警见 [R2 规则](../../docs/R2规则.md)。

核对对象为本仓库的收盘监测代码。回放和计分位于单独的诊断模块，所有备选方案分别与同一现行基线比较。

## A. 逐条核对

### A1　ARMED 和内部级别会持续多久

正常逐日运行时，两者都没有按时间自动清零的逻辑。新状态初始化为未 ARMED、级别 0。当天 O 项不再满足两条，先前的 ARMED 仍可沿用。L2 即使由近高点入口触发，也会把内部级别升到至少 2，因此「内部级别 ≥ 2」和「已 ARMED」可以不同。[state.py 第 168 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/state.py#L168) · [state.py 第 196 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/state.py#L196) · [state.py 第 211 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/state.py#L211)

```python
would_arm = bool(state.get("armed", False)) or len(overheat) >= required
```

下列是失效检查中的三个原文片段。单笔 L2 超过 10 个交易日只更新该笔记录。若第 1 至第 10 个交易日的收盘严格高于信号日最高价，内部记录置位 `reset`，随后退出 ARMED、清空内部级别。当日仍会继续处理新的 O/T 条件。因此失效当天也可能再次入场监测。[state.py 第 126 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/state.py#L126) · [state.py 第 150 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/state.py#L150)

```python
if age > limit:
    event["status"] = "expired"
    event["age_sessions"] = age
elif age > 0 and close > float(event["signal_high"]):
    event["status"] = "invalidated"
```

```python
if not event.get("publication_only"):
    reset = True
```

```python
if reset:
    state["current_level"] = 0
    state["armed"] = False
    state["armed_since"] = None
    state["armed_signals"] = []
```

### A2　T6 比较了哪一个高点

价格必须严格超过**此前 20 个交易日**的最高价。RSI 则与截至上一交易日所知的最近一个已确认波段高点的 RSI 比较，至少低 5 点。代码没有比较当日最高价与该波段高点的价格，也没有限制该点距今天的交易日数。一个较老且明显更高的波段点也可提供 RSI 参照。左右各 5 根日线确认及向后移一格的读取避免借用当日才确认的波段点。[signals.py 第 47 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/signals.py#L47) · [signals.py 第 62 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/signals.py#L62) · [indicators.py](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/indicators.py)

```python
is_20d_high = high > prev_high20
```

```python
last_swing_rsi = _num(row, "latest_swing_high_rsi")
if is_20d_high and math.isfinite(last_swing_rsi) and _num(row, "rsi14") <= last_swing_rsi - float(rules["t6_rsi_divergence"]):
    found.append("T6")
```

### A3　仅凭近高点入口能否出现 T4

不能。设当日收盘为 C，前收盘为 P，含当日的 60 日最高价为 H。正常日线满足 H ≥ P。若当日跌幅 ≥ 7%，则 C ≤ 0.93P ≤ 0.93H，所以 `1 − C/H ≥ 7%`，与仅近高点入口的 `1 − C/H < 5%` 矛盾。已 ARMED（含当天刚进入）时可以满足 T4，此时距高点须在 **[7%, 10%)** 内，且量比 ≥ 2。[signals.py 第 40 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/signals.py#L40) · [signals.py 第 58 行](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/signals.py#L58)

### A4　价位和日期在哪里

| 范围 | 核查结果 |
|---|---|
| O/T/C 在线公式 | T7 的 281 美元来自 `thresholds.reversal.key_level`。在 `signals.py`、`state.py` 的现行信号公式中未发现另一个 MRNA 绝对股价或硬编码日历日期。比例、窗口及兼容旧配置的缺省数值与绝对股价是不同概念。 |
| 线上有作用的配置日期 | `path_study.effective_from` 和 `schedule.first_trade_date` 都是 **2026-12-09**。前者切换新版 L3 趋势/模拟盘逻辑，后者确定空游标时首次收盘补跑的起点。历史回放显式开启 `historical` 时，L3 趋势检查覆盖整段历史。 |
| 配置中的事件和研究时间 | 固定事件为 2020-05-18、2020-11-16、2020-11-30、2020-12-18、2026-08-19。配置另含热身、训练、验证和三段展示区间。随机种子 20261209 仅用于重复抽样。这些值均可在配置中核对。 |
| 代码内固定的报告参照 | 原有 `backtest.py` 专看 **2021-08** 的高点，使用 **2020-01-01 至 2022-06-30** 的历史对照，并复查 **2021-01 约 $105** 和 **2024-02 约 $100** 的 L3（附近 ±45 自然日及 ±25%）。此外有 2018-10-01 热身、2020-01-01 评价的缺省日期。它们不决定当天的 L2。 |

线上配置见 [config.yaml](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/config.yaml)、[状态判断](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/state.py#L239) 和 [收盘通知](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/runtime.py)。指定月份、价位与日期可查[原回测](https://github.com/hao2leaf/top-signal-monitor/blob/8f39d48/mrna_monitor/backtest.py)。本诊断也显式列出了用户指定的顶部窗口，仅用于事后计分。

## B. 样本与度量

- 数据为本项目的 MRNA 常规时段 Yahoo Finance 日线快照，原始来源备注见项目既有行情报告。压缩快照随诊断提交。逐行核对交易日历、日期唯一性和 OHLCV。IPO 以来的数据用于热身，2020 年首个交易日按既有回测从空状态开始。2023 年只延续状态、波段和簇。训练与验证的收益观察窗口分别截止于各自最后一个交易日。未走满 10/20 日的记录保留事件数，相应指标留空。
- 一个事件为一个收盘日发出的一组新 T 代码，同一波段的重复命中已去重。「单项」和「精确组合」互斥。「含该项的组合」可重叠。另按当日所有原始命中的 T 代码提供完全相同的拆分，便于识别已去重的伴随条件。
- 入口互斥。同日达到 ARMED 或已经处于 ARMED 的事件归 ARMED，即使同时距高点小于 5%。只有没有 ARMED 的近高点事件归另一组。ARMED 年龄为当前交易日序号减本轮开始日序号，开始当天为 0。仅近高点事件没有本轮 ARMED 年龄。
- 10 日未失效的两种标准分别用信号日最高价和**信号日前 20 根日线**的最高价。之后第 1 至第 10 个交易日所有收盘均 ≤ 参照价，才计未失效。等于参照价仍有效。两种标准在同一批信号上评分。备选标准不反过来改变回放状态。
- 方向胜率为第 10 个交易日收盘**低于**信号日收盘的比例，平收不计胜。另列 20 日方向胜率。失效与方向胜率分别统计。所有二项比例附双侧 Wilson 95% 区间，分母为实际具有完整标签的观测数。分母为零时留空。事件间可有关联，因此同时报告按簇首计算的区间。[Wilson 区间公式](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)
- 对 H = 10、20，按信号收盘 C 至未来 H 日最低价 L、最高价 U 计算 `max(0,C−L)/ATR14₀` 与 `max(0,U−C)/ATR14₀`。另算窗口内按先后顺序的最大峰谷回撤、谷峰上涨。起点为信号收盘，此后用较早交易日的高/低与较晚交易日的低/高比较，同一根 K 线不假定先高后低。四项都除以**信号日** ATR14。报告表为各事件极值的算术均值，明细另列每次值，分组 CSV 同列均值、中位数与组内最大值。
- 同级相邻通知间隔 ≤10 个交易日链式归簇，簇跨度可以超过 10 日。连续全时间轴建簇，按簇首所属区间归属。簇级收益、失效、入口、代码都取簇首日，避免重复计算一串提醒。
- 随机基准匹配每个样本组的**日历年 × 相对 SMA200 趋势状态**（上方、下方、等于或未知）。在同一时期有完整 10 日标签的所有交易日中，分层无放回抽取相同的数量，保留真实信号日在池中，重复 1,000 次。事件组和簇首组分别匹配。每次抽样同时计算两种失效口径。报告给出分层加权基准、随机分布中央 95% 范围、信号在随机分布的中位秩分位数，并单列固定种子第一组实际抽样的 Wilson 区间。1,000 次抽样不会把独立样本数放大 1,000 倍。

## C. 六个互相独立的对照

| 方案 | 固定解释 |
|---|---|
| a | 距最近一次同日满足 ≥2 个 O 条件已满 20 个交易日，或收盘严格低于 SMA50，当天检查 T 前清除 ARMED。第 20 个无过热交易日即退出。持续过热刷新计时。低于 SMA50 当日不能重入，其后可重新过热入场。仅调整 ARMED，仍保留近高点入口和已有 L2 的失效记录。 |
| b | 仅允许 ARMED 入口。当天刚进入 ARMED 也可检查 T1–T7。 |
| c | 同波段去重后，只剩 T8 一个新代码时不记录或推送 L2，也不消耗这次 T8 的去重资格。与其他新 T 代码同日出现时允许。 |
| d | 原 T6 的新高和 RSI 背离仍须满足。另要求当日最高价严格超过参照峰价，且距参照峰**发生日**为 1 至 60 个交易日（含 60），使用前一收盘已确认的峰。 |
| e | 「主要波段」沿用项目唯一既定的左右各 5 根日线确认的唯一波段高点，不另设显著性门槛。取前一收盘已确认的最近峰 P。T7 改为当日最高价 > P 且收盘 < 0.98P。不另加 d 的 60 日限制。 |
| f | 使用原程序的强制筛选回测入口。参考筛选失败仍记录内部 L2，只有筛选通过可对外发出，同波段的公开去重账本独立。 |

各方案从同一初始状态独立回放，改变内部 L2 的方案会随之改变后续失效和再武装路径。现行及 f 的逐日通知日期、代码、ARMED 起点分别与原版 `state.process_close` 自动核对。

**顶部与延迟。** 总体顶部清单取左右各 60 个交易日的唯一最高价，所需右侧行情必须在该统计期截止前可见。另取用户指定的 2021 年 8 月、2024 年 5–6 月区间最高价，同日去重。末尾尚未走满右侧 60 日的行情不能确认总体顶部。2024 年 5 月、6 月的单月高点再分别列出，仅供复核，避免给总体清单重复加权。顶部标签只参与事后计分，预警用的波段点始终按右侧 5 根确认。

对每个顶部，以峰值日前后各 10 个交易日内**最早**的同统计期 L2 计一次命中，首报日期减峰值日为提醒延迟，负数表示提前。窗口内没有 L2 即漏报，不填补漏报的延迟。另报只看峰日及之后的平均延迟、各方案与基线共同命中顶部的配对延迟差，以及共同波段的首报延迟差。所有差值单位均为交易日。缺少对应目标时不计算均值。
