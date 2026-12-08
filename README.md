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

先在仓库根目录执行一次收盘检查，验证行情、配置和通知渠道：

```powershell
python -m mrna_monitor.cli --mode close
```

`--mode auto` 用于 Actions：只在配置的美东时间窗口内运行。`--mode intraday` 和 `--mode close` 可手动指定运行方式；手动模式仍会跳过周末和 NYSE 休市日。

## 规则与计算约定

- 日线 SMA 是收盘价简单移动平均；ATR 使用 Wilder 平滑的 True Range；日线和周线 RSI 使用 Wilder 平滑。
- 周线由日线按周五收盘（`W-FRI`）汇总。周内 RSI、10 周均线和连续收阳数在每个交易日都只使用当时已出现的周内数据，避免回测偷看周五之后的数据。周线确认 C3 只在 NYSE 当周最后一个交易日计算，节假日短周也适用。
- 波段高低点要求左右各 5 根 K 线严格确认；信号只能从右侧第 5 根 K 线收盘后开始使用该拐点。
- 20 日新高指当日最高价严格高于前 20 根 K 线的最高价。T1 的“等于 20 日最高价”允许当日与区间内最高价并列。
- T2 =（创 20 日新高且收盘低于前一日最低价）或（看跌吞没）。T7 的 2% 收盘回落按 `收盘价 < key_level × (1 - 2%)` 计算。
- 离高点距离按 `(60 日最高价 - 当前价) / 60 日最高价` 计算。Level 2 的失效条件严格为信号后 10 个交易日内“收盘价 > 信号日最高价”；到第 10 日仍未突破则该事件结束观察，标为未失效。
- Level 3 只在已有 Level 2 后确认。C1 的“连续 2 天没有收回”按连续 2 个交易日收盘低于各自 SMA20 计算。C2 使用较低的已确认波段高点与其前方最近的已确认波段低点。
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

中山大学毕业生邮箱可按校方参数设置：`SMTP_HOST=smtphz.qiye.163.com`、`SMTP_PORT=465`、`SMTP_USE_SSL=true`、`SMTP_USER` 填完整邮箱地址、`SMTP_PASSWORD` 填网页“设置 → 客户端设置 → 进入设置”中生成的客户端授权密码（不是网页登录密码），`SMTP_FROM` 填同一发件邮箱。`SMTP_TO` 填接收提醒的邮箱地址。GitHub Actions 中将这些名称逐个添加为 Repository secrets；不要把授权密码写进仓库或发到聊天中。

通知包含信号级别、信号代码、价格、距 60 日高点距离、日/周 RSI、量比、相对 SMA10/20/50 位置和失效价位。Level 2 / Level 3 的操作提示按任务中给定的原文生成。内容是用户设定的规则提示，不会自动下单。

## GitHub Actions 部署

1. 将项目放进 GitHub 仓库并提交 `state.json`。
2. 在仓库 **Settings → Secrets and variables → Actions** 添加要使用的推送渠道 Secret，变量名见上表。
3. 确认默认分支允许 `GITHUB_TOKEN` 写入仓库内容（Actions 的 `contents: write` 权限）。
4. `.github/workflows/monitor.yml` 会在美东 15:20 和 16:30 检查，并包含 EDT/EST 对应的 UTC cron。脚本使用 `ZoneInfo("America/New_York")` 再核对本地时间窗口，因此每个季节另一个 UTC 时段会自动跳过；周末、NYSE 休市日也跳过。
5. 每次运行后工作流会把 `state.json` 变更提交回触发分支。数据异常会尝试发送“数据异常”通知并让任务失败，便于在 Actions 日志中看到。

GitHub Actions 的计划任务可能比 cron 时间晚几分钟；允许窗口在 `config.yaml` 中设为 15:10–15:35 和 16:20–16:50。盘中任务只在当日市场仍开放时运行。盘中价和 yfinance 行情存在数据商延迟风险。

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

Regime 前提在 `config.yaml` 可调：收盘较 SMA50 高至少 30% 或 60 日涨幅至少 80%，并且收盘价距滚动 252 交易日最高价不超过 15%。不满足时信号只写入 `state.json` 的 `signal_log` 并标记 `suppressed_by_regime`，不改变监测等级、不推送。

Markdown 报告包含三段期间过滤前后的 O/T/C 信号数、L2 失效率和信号相对区间最高点的平均提前/滞后交易日；逐条 L2/L3 信号的 5/10/20/60 日收益、MAE、MFE；L2/L3 胜率与 MAE/MFE 中位数；全部 L3 的 60 日走势和 2021-01（约 USD 105）、2024-02（约 USD 100）附近信号复查。胜率按完整 60 日收盘收益为负计算；MAE 是最低点出现前的最大上行，MFE 是 60 日内最大下跌。`N/A` 表示后续数据不足 60 个交易日。

## 测试

每个 O1–O5、T1–T8、C1–C3 都有构造数据用例；新增测试覆盖 regime 的 OR/AND 边界、252 日高点和不通过时只记录不升级。手动回测 workflow 会先运行整套测试：

```powershell
python -m pytest -q
```

回测不计佣金、滑点、盘中成交差异和期权损益。信号表现只反映规则在指定历史区间的结果，不代表未来表现。
