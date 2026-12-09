# MRNA 见顶信号监测器

Python 项目按 `config.yaml` 中的确定公式监测 Moderna（MRNA）日线和周线行情。盘中任务发出临时预判；收盘任务回看当天的盘中预判，发送收盘确认或未成立，再更新 `state.json`。程序不做自然语言判定。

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

`--mode auto` 用于 Actions：只在配置的美东时间窗口内运行。`--mode intraday` 和 `--mode close` 可手动指定运行方式；手动模式仍会跳过周末和 NYSE 休市日。

## 规则与计算约定

- 日线 SMA 是收盘价简单移动平均；ATR 使用 Wilder 平滑的 True Range；日线和周线 RSI 使用 Wilder 平滑。
- 周线由日线按周五收盘（`W-FRI`）汇总。周内 RSI、10 周均线和连续收阳数在每个交易日都只使用当时已出现的周内数据，避免回测偷看周五之后的数据。周线确认 C3 只在 NYSE 当周最后一个交易日计算，节假日短周也适用。
- 波段高低点要求左右各 5 根 K 线严格确认；信号只能从右侧第 5 根 K 线收盘后开始使用该拐点。
- 20 日新高指当日最高价严格高于前 20 根 K 线的最高价。T1 的“等于 20 日最高价”允许当日与区间内最高价并列。
- T2 =（创 20 日新高且收盘低于前一日最低价）或（看跌吞没）。T7 的 2% 收盘回落按 `收盘价 < key_level × (1 - 2%)` 计算。
- 离高点距离按 `(60 日最高价 - 当前价) / 60 日最高价` 计算。Level 2 的失效条件严格为信号后 10 个交易日内“收盘价 > 信号日最高价”；到第 10 日仍未突破则该事件结束观察，标为未失效。
- L1 只负责内部 ARMED。所有去重后的 L2 反转均记入内部状态；regime 只决定是否发布「L2 中期看跌观察」。同一波段里先屏蔽、后再次命中且满足 regime 时仍可首次推送。L3 不检查 regime，要求当前状态仍有 L2 前提、离 60 日高点至少 15% 且 C1/C2/C3 至少一项成立，标记「L3 短期反弹观察」。同一根收盘 K 线可以先记录 L2 后判定 L3。两条线均为**未验证，仅观察**。C1 的“连续 2 天没有收回”按连续 2 个交易日收盘低于各自 SMA20 计算。C2 使用较低的已确认波段高点与其前方最近的已确认波段低点。
- 去重按最新已确认波段高点的日期作为波段 ID；没有已确认高点时用数据起始日。每个信号在一个波段只推送一次。
- 盘中价来自 yfinance 的当日 1 分钟 K 线汇总，最新成交价作为临时收盘价。盘中状态只保存预判，不推进正式 ARMED/Level 2 状态。

阈值、指标长度、 key level、通知环境变量名和运行窗口都在 `config.yaml`。公式若需更改，修改 `mrna_monitor/signals.py` 或 `mrna_monitor/indicators.py`，阈值仍保持在 YAML。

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
4. **MRNA signal monitor** 在美东 15:00、15:15、15:30（盘中）和 16:20、16:35、16:50（收盘）触发。UTC cron 同时覆盖两种时差，程序检查实际纽约时段和 NYSE 日历。夏冬时重复候选会跳过；半日市过了实际收盘时间就跳过盘中检查。Actions 排队可能导致错过窗口。
5. 多次盘中检查只发布新代码；同一日的正式收盘只处理一次。盘中数据重试仍失败时发「盘中预判不可用」，收盘数据失败时发「数据异常」。后续检查仍可恢复。
6. 监测和独立的 **MRNA monitoring watchdog** 共用串行写入工作流、Python 3.11 及最新分支状态。每次尝试（含跳过或数据失败）写入并提交 UTC 心跳，成功完成取数和信号检查才更新 `last_success_session`。提交前拉取并 rebase；拉取或推送失败最多再试 3 次。若托管仓库禁止机器人推送或出现无法自动合并的冲突，工作流报错。
7. 看门狗在工作日 23:17 UTC 检查。连续两个已过收盘检查窗口的 NYSE 交易日均无成功检查，同一中断只提醒一次，恢复后重新计数。首次部署以开始监测日为起点。心跳提交保持仓库活动；如果整个账户的 Actions 停用、配额耗尽或通知渠道离线，仓库内的看门狗也可能无法送达。
8. 手动选择 **Actions → MRNA signal monitor → Run workflow**，勾选 `test_notify` 测试全部已配置渠道。测试不修改心跳或信号状态。未配置任何渠道或任一测试发送失败时测试返回失败。回测入口是另一个工作流 **MRNA backtest report**。

## 数据源扩展

`mrna_monitor/provider.py` 定义 `MarketDataProvider` 接口，需实现 `fetch_daily(symbol, start, end)` 和 `fetch_intraday(symbol, session_date)`，返回 OHLCV 的 pandas DataFrame / Series。新增 Polygon、Alpaca 或 Tiingo adapter 后，在 `create_provider()` 注册名称，并在 `config.yaml` 的 `data.provider` 选择。

## 回测与报告

```powershell
python -m mrna_monitor.backtest
```

回测按 yfinance → Stooq → 本地 CSV 的顺序取数，并要求数据覆盖到最新已完成的 NYSE 交易日。默认从 `config.yaml` 中的 2018-10-01 开始热身，分别统计 2020-01 至 2022-06、2022-07 至 2025-06、2025-07 至最新交易日；第三段的结束日自动按最新完成交易日确定。如果三种来源都不可用或数据落后，命令会失败并说明各来源错误，不会生成一份假称覆盖最新行情的报告。

本地 CSV 仅在 yfinance 和 Stooq 均失败时作为最后回退，默认路径为 `data/MRNA.csv`，可用 `--input-csv path.csv` 指定备用文件。CSV 需要包含 `Date,Open,High,Low,Close,Volume` 列，并至少有最新已完成交易日的数据。

若当前网络或代理阻断数据源，将代码推送到 GitHub 后，进入 **Actions → MRNA backtest report → Run workflow** 手动触发；完成后在运行页面的 **Artifacts** 下载 Markdown 报告和图表。工作流使用同样的 yfinance → Stooq → 本地 CSV 顺序。

输出：

- `reports/backtest_report.md`
- `reports/mrna_backtest.png`

L2 发布前提为（收盘较 SMA50 高至少 30% 或 60 日涨幅至少 80%）且距 252 日高点不超过 15%。L3 仅使用内部 L2 前提、自己的 60 日回撤门槛和 C 信号。仓库自带配置使用 `regime_filter.scope: l2_notifications`。直接使用第二轮旧配置的调用方仍可重现旧规则；升级时请一并更新 config.yaml。

### 如何读回测

- 主检验按同等级连续命中间距 ≤10 个交易日链式分簇，取簇首。L2 分别观察 20/40/60 日看跌，L3 观察 5/10/20 日看涨。每笔显示标的及方向收益、持有期 MAE/MFE、期权估算盈亏，同时按 SMA200 上下方拆分。
- 期权用滚动 20 个交易日的收盘对数收益估算年化波动率，IV 取其 1.2 倍。L2 模拟 60 自然日 put，L3 模拟 21 自然日 call。报告分别给出各持有期估值和最终到期损益。单位、利率、到期休市处理及成交假设写在报告中。
- 先固定成功标准，再回放。2020–2022 年只使用当时已成熟的训练样本选择单特征阶段切点；从 2024 年起原样检验。随机基准按年份和均线分组匹配，1000 次，种子固定。无完整未来窗口或无法定义的盈亏比显示“—”。报告列出各段实际数据来源。
- 所有方向标签与模型盈亏均为**未验证，仅观察**。

## 测试

```powershell
python -m pytest -q
```
