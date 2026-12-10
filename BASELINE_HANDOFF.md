# MRNA 见顶监测 · Baseline 交接

当前回测按 R1a 逐收盘生成 L2、L3，每轮允许一次合格新信号换仓。轮首与换入首仓各自定时补一张，换入后等待全轮平仓。逐笔、极端盈利剔除及 5/10/15 日择时统计见[现行报告](R1a回测/回测与逐笔交易.md)。复算及扩展步骤见[流程](R1a回测流程.md)。下文的冻结结果按各节注明的历史版本解读。

冻结提交为 `c6d75df58fbba85f085bec2b0b36025b581e009a`，配置 SHA-256 为 `2908be92892933e22d254faae264367056277cb110fa9969abc670687445730f`。本项目全套 184 项测试及 Ruff 通过。配对的 OKTA 冻结提交为 `3f4f8785c6c9ca9d5a21e76d19573b894add6c85`。

**本地冻结基线（2026-12-11）为 a+d+e、R1a 与 cluster_or_fill。** MRNA 的 5 封 L2 和 2 封后续失效提醒差异属于 R1a 修复的预期结果，全部早于部署。历史实际投递记录保持原样。两段回放新增的资格失效邮件分别为 1 封和 3 封。MRNA 的 20 个 L3 候选、13 次单腿入场和 26 张合约与 R0 一致，13 封独立 L3 邮件均在收盘发送。 [双项目冻结清单](../OKTA见顶预测/reports/okta_l3_round3/FREEZE.md) · [逐封核查](../OKTA见顶预测/reports/okta_l3_round3/README.md)

下文保存 2026-12-09 截点、提交 `4812ae9` 的原交接说明。表中的分支、配置与测试数字均对应当时的 a+d+e 版本。 [原基线结果索引](reports/baseline/README.md)

## 1. 先认清版本

| 对象 | 本次核验结果（北京时间 2026-12-11） |
|---|---|
| 本地项目 | `D:\个人数据\生活\副业\预测\MRNA见顶预测`。本地 `main` 的 HEAD 为 `4812ae9`，工作目录还包含后续回测工具、报告和可选规则代码。这些本地文件也是交接的一部分。 |
| GitHub 默认分支 | `origin/HEAD → refs/heads/main`。只读查询得到 `4812ae9908c060577fb3c9ece954f71fb3ead4f2`，对应 a+d+e 的切换提交。[GitHub 提交](https://github.com/hao2leaf/top-signal-monitor/commit/4812ae9908c060577fb3c9ece954f71fb3ead4f2) |
| 实际运行 | 核验时在监测工作流中看到的最近一次定时运行是 #13。北京时间 **12-10 17:47:28** 触发，成功结束，运行详情关联的提交为 `24de83b`。a+d+e 的提交时间为 **12-10 19:51:51**。截至核验时，运行历史尚未显示使用新提交的监测记录。[运行 #13](https://github.com/hao2leaf/top-signal-monitor/actions/runs/48518200138) · [工作流历史](https://github.com/hao2leaf/top-signal-monitor/actions/workflows/monitor.yml) |
| 默认规则是否一致 | 用远端提交的独立代码快照和本地工作目录分别从空的信号状态回放。2020-01-02 至 2026-12-09 共 1,744 个收盘，两边的 **56 个 L2、20 个 L3 候选、13 个模拟价差记录**逐日、逐代码一致。两份 YAML 的差异位于 `backtest` 研究配置。 |
| 如何判断以后的一次运行 | 在 Actions 打开对应 run，查看事件、分支、提交链接和 `Run scheduled monitor` 日志，再查该分支 `state.json` 的 `last_processed_date` 与 `close_results`。`last_run_utc` 表示程序到过记录心跳的步骤。 |

监测工作流调用仓库内的可复用工作流，检出触发分支 `github.ref_name`，随后执行 `python -m mrna_monitor.cli`。CLI 默认读取根目录 `config.yaml`。本地 `backtest.variants.enabled` 为 `false`。V3 的 `config.proposed.yaml` 是独立研究配置，当前工作流没有引用它。需要追溯 GitHub 以后实际取用的代码时，可在仓库根目录只读执行 `git ls-remote --symref origin HEAD refs/heads/main`。[定时入口](.github/workflows/monitor.yml) · [实际执行与回写](.github/workflows/run-monitor.yml) · [CLI](mrna_monitor/cli.py) · [默认配置](config.yaml)

常规检查计划在美东 15:00、15:15、15:30 及 16:20、16:35、16:50 触发，备用检查在北京时间周二至周六 07:10、09:10 触发。普通运行先按 NYSE 日历补齐 `last_processed_date` 之后已收盘的交易日。交易时段再计算盘中预判。

## 2. 从行情到邮件

| 接手的问题 | 去哪里看 |
|---|---|
| 从哪里取行情、怎样防止前视 | `provider.py` 提供日线和盘中接口。`indicators.py` 计算均线、RSI、ATR、当时可见的周线和波段引用。周五休市时以该周最后交易日确认 C3。波段高低点要等右侧第 5 根收完。[行情](mrna_monitor/provider.py) · [指标](mrna_monitor/indicators.py) |
| 为什么触发或没有触发 | `signals.py` 计算 O/T/C 公式。`state.process_close` 决定 ARMED、内部级别、波段去重和失效。阈值在 `config.yaml`。[公式与阈值解释](MRNA_L2_L3_判断与提醒规则.md) · [信号](mrna_monitor/signals.py) · [状态机](mrna_monitor/state.py) |
| 为什么有候选但没有 L3 邮件 | 公式通过后，`paper.prepare_entry` 再查同日记录、同簇持仓和价差能否构建。`runtime.py` 处理盘中预判、收盘确认或未成立，以及通知去重。`notifier.py` 读取已配置渠道的环境变量。[模拟仓](mrna_monitor/paper.py) · [运行流程](mrna_monitor/runtime.py) · [推送配置](README.md#推送密钥) |
| 哪些文件延续到次日 | 根目录 `state.json` 保存正式收盘游标、内部级别、已用代码、投递记录、盘中预判和 `paper_l3`。Actions 将状态及模拟盘摘要回写到运行分支。线上仓位从实际推送开始积累。[线上账本](reports/paper.md) · [健康检查](.github/workflows/watchdog.yml) |
| 哪些文件影响价差 | `path_options.py` 负责构建和估值，`reports/trained_paths.json` 是运行时读取的冻结模型。默认关闭 SMA200 斜率开关，选择 `L3_slope_off`。该模型选用牛市看涨价差，21 个自然日、买腿约 0.50 delta、卖腿目标为标的价 × 1.30，采用分批止盈。[定价代码](mrna_monitor/path_options.py) · [模型](reports/trained_paths.json) |

**L2「止盈/减仓提醒」**。同日两项 O 可进入 ARMED。连续 20 个交易日未再满足两项 O，或收盘 < SMA50，关闭 ARMED 入口。ARMED 或距 60 日高点 <5% 时检查 T1–T8。每个波段首次出现的新 T 都尝试通知，邮件注明涨幅与 52 周高点两项筛选结果。T6 要求突破 60 个交易日内的已确认参照高点并出现 RSI 背离，T7 用上一已确认高点判断冲高回落。内部 L2 后第 1–10 个交易日若收盘严格高于信号日最高价，该笔失效并重置顶部警告。走完观察期本身不会把内部级别降为零。[a+d+e 上线依据](reports/l2_combined/README.md)

**L3「上升趋势回调买点」**。当日处理完 L2 后，内部级别 ≥2、距含当日的 60 日最高 High 回撤 ≥15%、收盘 > SMA200，再检查该波段尚未用过的 C1/C2/C3。C1 看连续两日收在 SMA20 下方，C2 看较低波段高点后的破低，C3 看周收盘低于十周均线。同簇按相邻 L3 候选间隔 ≤10 个交易日连在一起。已经推送的 L3 在后续收盘首次跌破信号日最低价时有独立的「离场」提醒。两类信号均为“未验证，仅观察”。[逐日阻断与七个窗口](reports/l2_l3_variants/README.md)

## 3. 接手续跑与复算

使用 Python 3.11。以下命令均从 MRNA 仓库根目录运行。Windows 已有虚拟环境时，`python` 可替换为 `.\.venv\Scripts\python.exe`。在新虚拟环境中，安装项目依赖后可用 `python -m pip install ruff` 安装代码检查工具。本次交接通过了全部 178 项测试。[依赖](requirements.txt) · [安装与部署](README.md#环境与安装)

```powershell
python -m pytest -q
python -m ruff check .
python scripts/export_baseline.py
```

最后一条是离线只读核对，直接从冻结账本重算整理版，校验日期、合约归属、金额和源文件摘要。若需重建归档，使用 `python scripts/export_baseline.py --write`，该命令只写日期命名的本地 JSON。[导出程序](scripts/export_baseline.py) · [结果与字段说明](reports/baseline/README.md)

要从 OHLCV 开始独立重跑单腿策略，请使用冻结价格与确定的结束日。`--output` 的父目录接收生成的多份报告与 CSV。下面的命令会把新输出放到 `reports/_replay`，便于和归档比较。`l3_timed_signals.csv` 是候选决策，`l3_timed_legs.csv` 是逐张成交。交接时两份新输出与现行归档逐字节一致。

```powershell
python -m mrna_monitor.backtest --l3-cluster-only --snapshot reports/l2_diagnostics/prices.csv.gz --end 2026-12-09 --output reports/_replay/run.md
```

| 其他复现入口 | 产物或用途 |
|---|---|
| `python -m mrna_monitor.l2_combined` | 回放切换前后规则，写 `reports/l2_combined` 的比较报告与差异清单。正常复算无需迁移线上状态。 |
| `python -m mrna_monitor.baseline_diagnosis` | 用冻结合约核对择时、期权归因、资金占用和等 delta 正股对照，写 [Baseline 收益诊断](reports/baseline_return_diagnosis.md)。 |
| `python -m mrna_monitor.a_robustness` | 从 `reports/variants` 读取已冻结参数，生成 [A1/A2 对照](reports/a_vs_baseline_robustness.md) 与逐信号差额。 |
| `python -m mrna_monitor.l2_l3_study` | 离线重建 [L2/L3 变体报告](reports/l2_l3_variants/README.md)、四张明细表及建议配置。 |
| `python -m mrna_monitor.cli --mode auto` | 使用已配置渠道真实发送通知，并可能更新正式状态。正常运行由 GitHub Actions 调用。`--test-notify` 会真实发送渠道测试，绕过监测状态。 |

## 4. 已做的研究如何接着用

主研究账本使用已去重的 **L3 收盘候选**。接受后次日开盘买 1 张虚值 3% call，首仓实际买入满 7 个自然日再补 1 张，到期锚定原信号日后 21/28 个自然日。每张独立按收盘检查止盈，下一开盘成交，最迟到期日开盘退出。补仓后第 4 个交易日收盘才重新接受新 L3。开盘估值用前一收盘已知的波动率。线上价差门槛与单腿冷却各有自己的账，两个 `13` 在本次冻结样本恰好对应相同日期。[完整买卖规则](MRNA_L3_交易规则.md) · [逐笔与 K 线](reports/l2_combined/l3_calls/README.md)

复用时先确定样本和分母。`reports/l2_combined/l3_calls/` 是 a+d+e 的 **20 个候选、13 次入场**。根目录 `reports/l3_timed_*` 的这批留档对应先前规则的 **15 个候选、11 次入场**。`reports/l2_diagnostics` 中旧版状态机的说明属于切换前审计，其价格快照仍用于现行复算。A/B/C/D 研究改变交易结构，V1–V7 研究信号和入场时机，均各有独立报告。所有资料的用途、最值得复用的文件和已核对的金额见[结果索引](reports/baseline/README.md)。
