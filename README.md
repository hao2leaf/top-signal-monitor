# 美股 R2 收盘预警

跟踪 **MRNA、CRWD、PANW** 的 L2 反转提醒和 L3 回调信号。每个标的独立计算，每周六合并发一封中文邮件。

## 预警怎么看

- **L2** 标明当天新增的 T 代码、信号日高点，以及距 52 周高点、相对 SMA50 溢价、60 日涨幅的参考筛选结果。参考筛选未通过的 L2 也提醒。
- **L3** 在原有趋势、回撤和波段条件上，要求信号日前 **10 个完整交易日**中至少 **4 日**收盘严格高于各自的 SMA20。每个通过 R2 的新信号都发收盘提醒，正文标明簇首日。相邻信号相距不超过 10 个交易日归入同簇。
- 常规或提前收盘前一小时可出现盘中预判。L2 预判发给已配置的渠道，L3 的邮件等正式收盘确认。收盘后还会跟踪历史 L2 失效和 L3 跌破信号日低点。完整条件见 [R2 判断与提醒规则](docs/R2规则.md)。

## 每周六的邮件

计划北京时间 **周六 10:17** 发出，覆盖刚结束的美东周一至周五。三只股票合在一封里，逐只列出正式 L2、L3 的次数、日期、代码、收盘价和当周涨跌幅。无信号的标的明确写「本周无 L2、L3 收盘信号」。节假日按美股交易日历计算，缺行情日单列为「待核实」。

周六 14:17、18:17（北京时间）安排补发检查。同一交易周共用一个发送记录，SMTP 已确认的周报在补发检查时跳过。GitHub Actions 的定时任务可能排队，实际到达时间会略晚。[预警与周报工作流](.github/workflows/monitor.yml) · [GitHub 定时任务说明](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

## 增加标的

在 [config.yaml](config.yaml) 的 `symbols` 列表末尾添加一行美股代码并合并到默认分支，例如 `- OKTA`。下一次运行自动抓取该标的的美元常规时段日线、计算指标、建立独立的记录，并纳入当周邮件。首次加入时只向外提醒最近一个已收盘日的新信号。能取得的本周历史信号会计入周报。

可先执行 `python -m mrna_monitor.cli --mode backtest --symbols OKTA` 单独回放新代码。`backtest` 和 `weekly-preview` 接受临时的 `--symbols` 清单，线上发送使用已提交的配置。

## 本地复核

使用 Python 3.11 和仓库根目录执行以下命令。第一组命令用仓内快照生成逐日信号与可拖动、缩放的 K 线图，也可直接下载下表的 HTML 在浏览器打开。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m mrna_monitor.cli --mode backtest --offline --trade-date 2026-12-09 --symbols MRNA CRWD PANW
python -m mrna_monitor.cli --mode weekly-preview --offline --trade-date 2026-12-04 --symbols MRNA CRWD PANW
```

| 标的 | 2020-01-01 至 2026-12-09 收盘 L2 | 收盘 L3 | 历史报告 |
|---|---:|---:|---|
| MRNA | 51 | 14 | [信号明细](reports/R2/MRNA/signals.csv) · [K 线图](reports/R2/MRNA/K线.html) |
| CRWD | 51 | 8 | [信号明细](reports/R2/CRWD/signals.csv) · [K 线图](reports/R2/CRWD/K线.html) |
| PANW | 41 | 5 | [信号明细](reports/R2/PANW/signals.csv) · [K 线图](reports/R2/PANW/K线.html) |

在线回放执行 `python -m mrna_monitor.cli --mode backtest`。也可在 Actions 运行 **R2 historical signal report** 并下载打包结果。行情来自 Yahoo Finance 常规时段 OHLCV，收盘均线使用与图表相同的 Close。程序逐日核对交易日历和价格完整性。[历史回放工作流](.github/workflows/backtest.yml)

## 运行与投递

在 GitHub 仓库的 Actions secrets 中配置 `SMTP_HOST`、`SMTP_FROM`、`SMTP_TO`。若服务商要求登录，设置 `SMTP_USER`、`SMTP_PASSWORD`。默认使用 587 端口及 STARTTLS，465 默认使用 SSL。配置可由 `SMTP_PORT`、`SMTP_USE_TLS`、`SMTP_USE_SSL` 覆盖。日常预警还可沿用 Telegram、Bark 或 Server 酱。周报通过 SMTP 投递。

预警与周报使用同一份 [state.json](state.json) 记录各标的最近确认日期、待发通知以及按渠道保存的发送记录。收盘任务自动补查上次成功处理之后的交易日，行情持续落后会发延迟提醒。需要核查某周时，在 **R2 stock signal monitor** 选择 `weekly-preview` 并输入当周周五日期，可在运行日志查看邮件正文；选择 `weekly` 则按该周发送记录处理投递。

[MRNA 历史 L2 诊断](reports/l2_diagnostics/README.md) 和 [R1a 正股择时统计](R1a回测/择时统计.csv) 保留原研究日期与口径。历史 [逐日归因及变体对照](reports/l2_l3_variants/README.md) 保留正股字段，使用 [R1a 复核流程](R1a回测流程.md) 可以独立验证冻结的价格和择时结果。当前监测和上表三份回放统一使用 R2。
