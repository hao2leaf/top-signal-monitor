# R2 预警维护交接

当前默认清单为 MRNA、CRWD、PANW。规则全文在 [R2 判断与提醒规则](docs/R2规则.md)，增加标的只需修改 [监测清单](config.yaml)。

三个标的的首份对照从 2020-01-01 覆盖到 2026-12-09。仓内日线用于独立回放，[冻结事件表](tests/fixtures/r2_events.csv) 记录各标的的信号日期、代码、分簇及 L2 参考筛选结果。运行 `python -m pytest -q tests/test_r2.py tests/test_signals.py tests/test_indicators.py` 可逐项对照。

日常提醒、周六合并周报、补跑与渠道设置见 [运行说明](README.md)。发送记录和最近确认日保存在 [state.json](state.json)。
