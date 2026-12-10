# MRNA 见顶信号监测器

Python 项目按 `config.yaml` 中的确定公式监测 Moderna（MRNA）日线和周线行情。盘中任务发出临时预判；收盘任务回看当天的盘中预判，发送收盘确认或未成立，再更新 `state.json`。程序不做自然语言判定。

本期使用 R1a，每轮最多换入一次。候选日、首仓、补仓、盈亏剔除和匹配对照可在[逐笔报告](R1a回测/回测与逐笔交易.md)查看。[可平移 K 线](R1a回测/K线回测.html) · [批量复算流程](R1a回测流程.md) · [冻结交接](BASELINE_HANDOFF.md)

## 环境与安装

需要 Python 3.10 或更新版本。Windows PowerShell 示例：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

如果安装失败，先用 `.\.venv\Scripts\python.exe --version` 检查项目实际使用的 Python。旧的 Python 3.7 无法安装这里要求的 pandas 2.x，即使网络可用也会提示 `No matching distribution found`。

Windows 使用 Clash Verge 时，可以在“设置”查看当前的混合代理端口。假设端口为 7897，可在项目目录执行以下命令。请按实际端口替换，代理参数仅对这次安装生效。

```powershell
$proxyUrl = 'http://127.0.0.1:7897'
curl.exe --proxy $proxyUrl --head --max-time 15 https://pypi.org/simple/pandas/
.\.venv\Scripts\python.exe -m pip install --proxy $proxyUrl --index-url https://pypi.org/simple -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

单独检查已配置的推送渠道（会真实发送测试消息，完全不读写 state）：

```powershell
python -m mrna_monitor.cli --test-notify
```

任何时间运行 `python -m mrna_monitor.cli` 都会补齐已收盘交易日。手动指定截止日用 `python -m mrna_monitor.cli --trade-date 2026-12-09`。已经处理的日期返回留存的收盘摘要。

## 规则与计算约定

- 日线 SMA 是收盘价简单移动平均；ATR 使用 Wilder 平滑的 True Range；日线和周线 RSI 使用 Wilder 平滑。
- 周线由日线按周五收盘（`W-FRI`）汇总。周内 RSI、10 周均线和连续收阳数在每个交易日都只使用当时已出现的周内数据，避免回测偷看周五之后的数据。周线确认 C3 只在 NYSE 当周最后一个交易日计算，节假日短周也适用。
- 波段高低点要求左右各 5 根 K 线严格确认；信号只能从右侧第 5 根 K 线收盘后开始使用该拐点。
- 20 日新高指当日最高价严格高于前 20 根 K 线的最高价。T1 的“等于 20 日最高价”允许当日与区间内最高价并列。
- T2 =（创 20 日新高且收盘低于前一日最低价）或（看跌吞没）。T4 仅在 ARMED 下可触发。单日跌幅 ≥ 7% 意味着距 60 日高点至少 7%，超过另一入口的 5% 上限。
- 同日满足至少两项 O 条件即可进入或续期 ARMED。连续第 20 个交易日仍无两项 O，或收盘严格低于 SMA50，当天先退出 ARMED。跌破 SMA50 当天即使有两项 O 也退出。退出仅关闭 ARMED 入口，内部 L2 仍按原失效规则管理。
- T6 要求创 20 日新高，当日最高价还须严格高于前一已确认波段高点。该点距今最多 60 个交易日，且当日 RSI 至少低 5 点。T7 要求当日最高价严格突破前一已确认波段高点，且收盘严格低于该价 × 0.98。两条均用截至上一交易日已确认的最近高点，T7 无 60 日限制。
- 离高点距离按 `(60 日最高价 - 当前价) / 60 日最高价` 计算。Level 2 的失效条件严格为信号后 10 个交易日内“收盘价 > 信号日最高价”；到第 10 日仍未突破则该事件结束观察，标为未失效。
- L1 只负责内部 ARMED。每个新触发的 L2 反转都会推送「止盈/减仓提醒」。邮件逐项列出距 52 周高点和涨幅条件的结果、实测值与门槛。涨幅条件中，SMA50 偏离和 60 日涨幅满足任一项即可。L3 不检查 regime，要求当前状态仍有 L2 前提、离 60 日高点至少 15% 且 C1/C2/C3 至少一项成立，同时收盘严格高于 SMA200 时发布「上升趋势回调买点」；不通过只记日志。同一根收盘 K 线可以先记录 L2 后判定 L3。两条线均为**未验证，仅观察**。C1 的“连续 2 天没有收回”按连续 2 个交易日收盘低于各自 SMA20 计算。C2 使用较低的已确认波段高点与其前方最近的已确认波段低点。
- 去重按最新已确认波段高点的日期作为波段 ID；没有已确认高点时用数据起始日。每个信号在一个波段只推送一次。
- 盘中价来自 yfinance 的当日 1 分钟 K 线汇总，最新成交价作为临时收盘价。盘中状态只保存预判，不推进正式 ARMED/Level 2 状态。

[组合规则回测和状态迁移](reports/l2_combined/README.md)列出新旧 L2 和 L3 的逐日差异。

阈值、指标长度、通知环境变量名和首次补跑日期都在 `config.yaml`。公式若需更改，修改 `mrna_monitor/signals.py` 或 `mrna_monitor/indicators.py`，阈值仍保持在 YAML。

## 推送密钥

程序支持同时启用一个或多个推送渠道。密钥只从环境变量读取，`config.yaml` 只保存变量名。

| 渠道 | 环境变量 |
|---|---|
| Telegram | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` |
| Bark | `BARK_KEY` |
| Server酱 | `SERVERCHAN_SENDKEY` |
| SMTP 邮件 | `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_TO`, `SMTP_FROM`, `SMTP_USE_TLS`, `SMTP_USE_SSL` |

本地 PowerShell 当前会话示例（替换为自己的值）：

```powershell
$env:TELEGRAM_BOT_TOKEN = "..."
$env:TELEGRAM_CHAT_ID = "..."
python -m mrna_monitor.cli --mode close
```

SMTP 邮件支持 STARTTLS 和 SSL。端口为 465 时默认使用隐式 SSL；其他端口默认使用 STARTTLS（`SMTP_USE_TLS=true`）。也可设置 `SMTP_USE_SSL=true/false` 明确选择 SSL 模式。SMTP 用户名可留空，但服务器、收件人和发件人必须配置。若没有可用渠道，程序会在日志中明确标出未送达；若已配置的渠道全部发送失败，运行会报错。

通用 SMTP 示例（每个名称在 GitHub 的 **Repository secrets** 中单独保存）：

| 名称 | 示例值 |
|---|---|
| SMTP_HOST | smtp.example.com（换成服务商的发件服务器） |
| SMTP_PORT / SMTP_USE_SSL | 465 / true |
| SMTP_USER / SMTP_FROM | alerts@example.com |
| SMTP_PASSWORD | 服务商签发的应用或客户端授权密码 |
| SMTP_TO | 接收提醒的邮箱，可与发件人相同 |

通知显示日期、代码、价格、距 60 日高点距离、RSI、量比、相对均线位置。L2 同时注明失效观察价。盘中预判会在收盘时分别发送【收盘确认】或【未成立】。

## GitHub Actions 部署

1. 将项目放进 GitHub 仓库并提交 `state.json`。
2. 在仓库 **Settings → Secrets and variables → Actions** 添加要使用的推送渠道 Secret，变量名见上表。
3. 确认默认分支允许 `GITHUB_TOKEN` 写入仓库内容（Actions 的 `contents: write` 权限）。
4. **MRNA signal monitor** 保留美东 15:00、15:15、15:30 和 16:20、16:35、16:50 的 UTC 定时配置，另在北京时间周二至周六 07:10、09:10 触发。所有普通运行先按 NYSE 实际收盘时刻补齐欠下的交易日，包含提前收盘。市场仍开放时，自动模式接着检查当日盘中行情。
5. 多次盘中检查只发布新代码；同一日的正式收盘只处理一次。盘中数据重试仍失败时发「盘中预判不可用」，收盘数据失败时发「数据异常」。后续检查仍可恢复。
6. 监测和看门狗共用串行写入工作流。首次从 `schedule.first_trade_date`（2026-12-09，含当天）开始，按日期逐日保存进度。数据缺失或处理失败会停在该日，下次从此处续跑。`state.json` 的 `close_results` 保存每日收盘价和推送信号，`last_processed_date` 表示最近一次完成的收盘。没有新工作时不写文件，运行时间可在 Actions 中查看。
7. 看门狗在周一至周五 23:17 UTC 触发。每次检查发现两个及以上已收盘交易日待补时，会先通过已配置渠道发送「收盘处理滞后」。同一段滞后只提醒一次，追平后重新计数。所有仓库工作流都未获调度时，仓库内的提醒也要等下次触发。
8. **Actions → MRNA signal monitor → Run workflow** 中，`trade_date` 留空会追平到最新收盘。填 YYYY-MM-DD 会补齐截至该日的缺口；已处理的日期只显示其原始结果。休市日和仍未收盘的日期会报错。单独勾选 `test_notify` 可发送渠道测试。

## 数据源扩展

`mrna_monitor/provider.py` 定义 `MarketDataProvider` 接口，需实现 `fetch_daily(symbol, start, end)` 和 `fetch_intraday(symbol, session_date)`，返回 OHLCV 的 pandas DataFrame / Series。新增 Polygon、Alpaca 或 Tiingo adapter 后，在 `create_provider()` 注册名称，并在 `config.yaml` 的 `data.provider` 选择。

## 回测与报告

现行回测在收盘严格低于 SMA200 时清除内部 L2/L3 资格。每个获准的首仓在成交满一周后补一张，补仓后的第 4 个交易日收盘恢复换入资格。每轮可接受一次新信号，下一开盘先平仍在的旧首仓，再开新首仓。换入仓也满一周补一张，原补仓独立退出。换入后须等全轮平仓再开下一轮。止盈按收盘触发、下一交易日开盘卖出。

复算 MRNA 快照可执行 `python -m mrna_monitor.batch_r1a --symbols MRNA --us-end 2026-12-09`。每笔日期、净盈亏、5/10/15 日择时和逐笔剔除见[本期报告](R1a回测/回测与逐笔交易.md)。历史研究对照见[冻结索引](BASELINE_HANDOFF.md)。

L2 回测分别统计全部触发与通过参考筛选的子集。实盘邮件覆盖全部新触发。

```powershell
python -m mrna_monitor.backtest
```

回测按 yfinance → Stooq → 本地 CSV 的顺序取数，并要求数据覆盖到最新已完成的 NYSE 交易日。默认从 `config.yaml` 中的 2018-10-01 开始热身，分别统计 2020-01 至 2022-06、2022-07 至 2025-06、2025-07 至最新交易日；第三段的结束日自动按最新完成交易日确定。如果三种来源都不可用或数据落后，命令会失败并说明各来源错误，不会生成一份假称覆盖最新行情的报告。

本地 CSV 仅在 yfinance 和 Stooq 均失败时作为最后回退，默认路径为 `data/MRNA.csv`，可用 `--input-csv path.csv` 指定备用文件。CSV 需要包含 `Date,Open,High,Low,Close,Volume` 列，并至少有最新已完成交易日的数据。

仓库附有截至 2026-12-08 的 [Yahoo 日线快照](data/MRNA.csv)。[季度业绩来源表](data/MRNA_earnings.csv)记录已公布财报日及对应 SEC 新闻稿。回测将这些日期和 yfinance 已发布财报去重，用实际持仓区间标记事件。推送里的未来财报日单独查询，无法取得时显示“未知”。

若当前网络或代理阻断数据源，将代码推送到 GitHub 后，进入 **Actions → MRNA backtest report → Run workflow** 手动触发；完成后在运行页面的 **Artifacts** 下载 Markdown 报告和图表。工作流使用同样的 yfinance → Stooq → 本地 CSV 顺序。

### 第四轮观察与模拟盘

- L2 是「止盈/减仓提醒」。L3 须有内部 L2、满足 C 确认与 60 日回撤门槛，且收盘 > SMA200。可在 `path_study.require_positive_slope` 开启 SMA200 最近 20 个交易日斜率严格大于零的附加条件。收盘首次跌破已推送 L3 当天最低价，单独提醒「离场」。这条提醒与虚拟合约的具体止损选择分别记录。
- 信号消息附未来 45 个自然日可查的财报日；来源无数据时显示“未知”。两条线均为**未验证，仅观察**。
- 同级相邻事件间距 ≤10 个交易日按原规则链式分簇。L3 的同簇仓位平仓后可响应新的 L3；同簇已有持仓时只记命中。盘中候选保存在 `provisional`，正式账本 `paper_l3` 只保留已推送的收盘确认单。每日收盘按实际经过的交易日补记估值、部分平仓、剩余份额和净盈亏。历史回放不写模拟盘，也不把历史盈利当作模拟盘盈利。
- 部署时一并提交 `reports/trained_paths.json` 和代码。模型分别冻结斜率开、关两组 L3 训练胜出参数。已有仓位保存自己的行权价、成本和退出参数。Actions 回测生成的模型放在 artifact 中，更新线上模型需要显式提交。每次正式收盘检查更新[模拟盘账本](reports/paper.md)。回测报告另附生成时的账本快照。

### 路径回测

- 路径逐个交易日用当时可得的 20 日波动率重估。只在 2020–2022 年已平仓样本上选参，2024 年起验证。2026 年 12 月之前的数据已经被看过，最终验证以模拟盘为准。L2 阶段分类器已从报告和决策中移除。
- L3 单腿覆盖 21/45/60/90 自然日与 0.30/0.40/0.50 delta；牛市价差买 0.50 delta、卖行权价为入场股价 1.30 倍的 call。L2 研究对照使用 60/90 日、0.30/0.40 delta 单腿或卖出约 0.15 delta 的熊市价差。
- 每个结构固定三种止盈、三种止损、10/20/30 个交易日时间止损。每天先查止损，再查止盈，到期强制结算。半仓规则在 +100% 卖半，余仓保护线为峰值减 50 个百分点且不低于 +50%。每一腿每次开平仓均按成交份额扣除 max(理论权利金 × 5%, $0.10/股)。默认主 IV 系数 1.2，另外对照 1.0 和 1.5；基础胜率、盈亏比和期望值都使用扣费后的结果。
- 财报、固定日期和 `path_study.additional_events` 只作事后归因。可在 `earnings_overrides` 补充已核实的财报日。财报覆盖未知的交易不进入剔除事件统计。固定持有参照继续采用原有按年份和 SMA200 分层的随机抽样。
- 在 `reports/backtest_report.md` 查看预设标准、训练参数、样本外结果、来源和模拟盘。完整结果见同目录的 `path_heatmaps.pdf`（每页一个分组）、`path_grid.csv`（所有参数和邻点稳定性）、`path_trades.csv.gz`（逐笔成本后盈亏、事件标记和实际退出时间）、`mrna_backtest.png`（K 线）。

## 测试

```powershell
python -m pytest -q
```
