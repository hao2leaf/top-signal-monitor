"""Offline charts, per-asset Markdown and cross-asset tables from the same result records."""

import html
import json
import os
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from .r1a_analysis import WINDOWS


def num(value, suffix="", signed=True):
    if value is None or pd.isna(value):
        return "—"
    return (f"{value:+,.2f}" if signed else f"{value:,.2f}") + suffix


def table(headers, rows):
    def line(cells):
        return (
            "| "
            + " | ".join(
                str(x).replace("|", "／") if x not in ("", None) else "—" for x in cells
            )
            + " |"
        )

    return "\n".join(
        [line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)]
    )


def write_chart(path, title, currency, frame, events, decisions, legs):
    def series(col):
        return json.loads(frame[col].to_json(orient="values", double_precision=8))

    by_day = {d["候选日"]: d for d in decisions}
    markers = []
    for event in events:
        row = {
            k: event[k]
            for k in (
                "date",
                "level",
                "pos",
                "codes",
                "close",
                "high",
                "low",
                "cluster",
                "screen",
            )
        }
        decision = by_day.get(row["date"]) if row["level"] == 3 else None
        if decision:
            row.update(decision=decision["决定"], why=decision["原因"])
        markers.append(row)
    fills = []
    for leg in legs:
        for key, side in (("买入日", "期权买入"), ("平仓日", "期权卖出")):
            if leg[key]:
                fills.append(
                    {
                        "date": leg[key],
                        "side": side,
                        "text": f"第 {leg['轮次']} 轮 · {leg['L3信号日']} {leg['仓位']} · "
                        + (leg["平仓原因"] if key == "平仓日" else leg["入场性质"]),
                    }
                )
    data = {
        "date": frame.index.strftime("%Y-%m-%d").tolist(),
        "currency": currency,
        "signals": markers,
        "fills": fills,
    }
    for key, col in (
        ("open", "Open"),
        ("high", "High"),
        ("low", "Low"),
        ("close", "Close"),
        ("volume", "Volume"),
        ("ma20", "sma20"),
        ("ma200", "sma200"),
    ):
        data[key] = series(col)
    template = Path(__file__).with_name("r1a_chart.html").read_text(encoding="utf8")
    path.write_text(
        template.replace("@@TITLE@@", html.escape(title))
        .replace(
            "@@DATA@@",
            json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/"),
        )
        .replace("@@PLOTLY@@", get_plotlyjs()),
        encoding="utf8",
    )


def assessment(stats):
    complete = stats[-1]["可匹配信号"]
    values = [s["匹配超额中位(pp)"] for s in stats]
    if any(v is None for v in values):
        return "完整对照样本不足，三个期限的优势无法一并判断。"
    positive = [str(w) for w, v in zip(WINDOWS, values) if v > 0]
    if len(positive) == 3:
        result = "三个期限的最高涨幅中位数都高于同年同条件对照。"
    elif not positive:
        result = "三个期限均未观察到正的匹配超额中位数。"
    else:
        result = "匹配后，仅 " + "/".join(positive) + " 个交易日窗口的超额中位数为正。"
    if complete < 10:
        result += f"三周仅有 {complete} 个可匹配信号，对单次行情较敏感。"
    return result


TIMING_METHOD = (
    "以每个原始 L3 收盘为基准，分别取随后 5、10、15 个交易日的最高 High，计算最高价相对信号收盘的涨幅。"
    "各期限只使用完整窗口，保留负值。普通日取同标的评估期间已具备 SMA200 的非 L3 日。"
    "匹配对照进一步限定在信号同年、收盘高于 SMA200、距含当日的 60 日最高价回撤至少 15% 的普通日。"
    "先用每次信号涨幅减去其对照日的中位数，再取这些差值的中位数，单位为百分点。"
    "相邻候选相隔不超过 10 个交易日并入同簇。窗口可能重叠，簇首列可检查重复信号的影响。"
)
OPTION_METHOD = (
    "每次启用信号于次日开盘买 1 张虚值 3% 的 call。以实际买入日加 7 个自然日安排必补的另 1 张，遇休市顺延。"
    "首张及补仓分别以原信号日加 21、28 个自然日为理论到期日，遇休市提前至最近交易日。"
    "补仓日和随后 3 个交易日冷却，从第 4 个交易日收盘可接收新信号。每轮最多换入一次。"
    "若旧首仓仍在持有，次日开盘卖出并买入新首仓，旧补仓独立平仓。若只剩补仓，同样可启用轮内新信号。"
    "换入的首仓按同样规则补一张。在途补仓、持仓及待卖仓全部完成后，下一次合格信号开新一轮。"
    "每张自其买入日起，第 0–13 个自然日收盘净收益严格超过 150%，或从第 14 天起严格超过 0%，在下一交易日开盘卖出。"
    "最迟于到期交易日开盘退出。"
)
PRICING = (
    "合约按 Black–Scholes 模拟，年利率为零，IV 取 20 日收盘对数收益年化波动率的 1.2 倍。开盘使用前一收盘可得的波动率。"
    "每边每股滑点取模型价的 5% 与 $0.10 两者中较大者，卖出净回收下限为零，每张 100 股。"
    "行权价和期限按公式连续构造，未核验交易所挂牌、逐笔报价和实际成交量。净盈亏已扣模型滑点。"
)
TRIM_METHOD = (
    "逐笔主口径把同一 L3 的首仓和补仓合成一笔，按已平仓交易组的净盈利美元额从大到小剔除。"
    "整轮口径把轮首和轮内换入合并，单张口径则逐张排序。三个口径独立计算，均只删正盈利，保留原成交顺序，"
    "同时移除对应投入。成本回报为剩余净盈亏除以剩余权利金投入，分母允许不同时点复用资金。"
)


def stock_rows(trim):
    rows = []
    for title in dict.fromkeys(r["口径"] for r in trim if r["口径"].startswith("正股")):
        block = [r for r in trim if r["口径"] == title]
        rows.append(
            [title]
            + [f"{num(r['剩余收益率中位(%)'], '%')}（{r['余下笔数']}）" for r in block]
        )
    return rows


def write_asset(path, result, groups, legs, audit, details):
    r = result
    stats = r["择时"]
    trim = r["剔除"]
    symbol = r["标的"]
    counts = r["计数"]
    spot = r["币种"]
    lines = [
        f"# {r['名称']}（{symbol}）R1a 回测与逐笔交易",
        (
            f"{r['首日']} 至 {r['末日']}，{r['交易日']} 个交易日。全部内部口径 L2 共 **{counts['L2']}** 日，"
            f"其中 {counts['L2筛选']} 日通过通知筛选。L3 收盘候选 **{counts['L3']}** 日，分属 {counts['L3簇']} 簇。"
        ),
        "[可平移的日 K 线](K线回测.html) · [全部收盘信号](收盘信号.csv) · [逐信号择时](L3择时明细.csv) · [盈利剔除明细](盈利剔除.csv)",
        "## L3 后的正股择时",
        assessment(stats),
        TIMING_METHOD,
        table(
            [
                "窗口",
                "完整信号",
                "信号最高涨幅中位",
                "普通日数",
                "普通日中位",
                "高于普通日（百分点）",
                "可匹配数",
                "匹配超额中位（百分点）",
                "簇首数",
                "簇首中位",
            ],
            [
                [
                    f"{s['交易日']} 日",
                    s["完整信号"],
                    num(s["信号中位(%)"], "%"),
                    s["普通日数"],
                    num(s["普通日中位(%)"], "%"),
                    num(s["相对普通日(pp)"]),
                    s["可匹配信号"],
                    num(s["匹配超额中位(pp)"]),
                    s["完整簇首"],
                    num(s["簇首中位(%)"], "%"),
                ]
                for s in stats
            ],
        ),
        "最高价衡量期间出现过的空间。固定持有对照统一使用信号次日开盘买入、第 15 个交易日收盘卖出的正股毛收益。",
    ]
    if r["期权"]:
        opt = next(z for z in trim if z["口径"] == "期权交易组")
        lines += [
            "## 看涨期权逐笔交易",
            (
                f"{counts['L3']} 个候选中，{counts['开仓']} 个首仓实际成交，含 {counts['换入']} 个轮内换入。"
                f"截至期末已平 {opt['余下笔数']} 个信号交易组，净盈亏 **{num(opt['剩余净盈亏($)'])} 美元**，累计成本回报 {num(opt['剩余成本回报(%)'], '%')}。"
            ),
            "[逐张成交、触发日和退出原因](逐张成交.csv) · [每个候选的接受或跳过原因](新信号决策.csv) · [交易组 CSV](交易组.csv)",
            table(
                [
                    "L3 信号日",
                    "首仓买入日",
                    "首仓平仓日",
                    "首仓收益率",
                    "首仓净盈亏 $",
                    "补仓买入日",
                    "补仓平仓日",
                    "补仓收益率",
                    "补仓净盈亏 $",
                    "整组净盈亏 $",
                    "整组收益率",
                    "轮次／入场",
                    "状态",
                ],
                [
                    [
                        f"[{g['L3信号日']}](K线回测.html#date={g['L3信号日']})",
                        g["首仓买入日"],
                        g["首仓平仓日"],
                        num(g["首仓收益率(%)"], "%"),
                        num(g["首仓净盈亏($)"]),
                        g["补仓买入日"],
                        g["补仓平仓日"],
                        num(g["补仓收益率(%)"], "%"),
                        num(g["补仓净盈亏($)"]),
                        num(g["整组净盈亏($)"]),
                        num(g["整组收益率(%)"], "%"),
                        f"{g['轮次']}／{g['入场性质']}",
                        g["状态"],
                    ]
                    for g in groups
                ],
            ),
        ]
        if not groups:
            lines.append("样本内无已启用的期权交易。")
        lines += [
            "## 去掉最大一笔、两笔盈利",
            TRIM_METHOD,
            table(
                [
                    "口径",
                    "目标剔除",
                    "实际剔除",
                    "剔除信号日",
                    "余下笔数",
                    "盈利笔数",
                    "剩余投入 $",
                    "剩余净盈亏 $",
                    "成本回报",
                    "逐笔回报中位",
                ],
                [
                    [
                        z["口径"],
                        z["剔除目标"],
                        z["实际剔除"],
                        z["剔除对象"],
                        z["余下笔数"],
                        z["盈利笔数"],
                        num(z["剩余投入($)"], signed=False),
                        num(z["剩余净盈亏($)"]),
                        num(z["剩余成本回报(%)"], "%"),
                        num(z["剩余收益率中位(%)"], "%"),
                    ]
                    for z in trim
                    if not z["口径"].startswith("正股")
                ],
            ),
            "## 期权成交规则与定价",
            OPTION_METHOD,
            PRICING,
        ]
    else:
        lines += [
            "## 港股逐个 L3 的正股表现",
            "华虹按港元正股行情评价。下表的固定持有回报可在统一进出日期下比较每笔表现。",
            table(
                [
                    "L3 信号日",
                    "确认代码",
                    "信号收盘 HK$",
                    "次日买入日",
                    "买入开盘 HK$",
                    "第 15 日卖出日",
                    "卖出收盘 HK$",
                    "随后 5 日最高涨幅",
                    "10 日",
                    "15 日",
                    "次日开盘至第 15 日收盘",
                ],
                [
                    [
                        f"[{str(z['L3信号日'])[:10]}](K线回测.html#date={str(z['L3信号日'])[:10]})",
                        z["代码"],
                        num(z["信号收盘"], signed=False),
                        z["正股买入日"],
                        num(z["正股买入开盘"], signed=False),
                        z["正股第15日卖出日"],
                        num(z["正股第15日卖出收盘"], signed=False),
                    ]
                    + [num(z[f"{w}日最高涨幅(%)"], "%") for w in WINDOWS]
                    + [num(z["15日持有涨跌(%)"], "%")]
                    for z in details.to_dict("records")
                ],
            ),
        ]
    lines += [
        "## 正股极端值敏感性",
        "各列为剩余样本的收益率中位数，括号内是笔数。每一行按自身指标从高到低只剔除正值。",
        table(["口径", "原样本", "去最大一笔", "去最大两笔"], stock_rows(trim)),
        "## 数据与信号口径",
        (
            "R1a 在收盘严格低于 SMA200 时清除内部级别与 ARMED 资格。此后须有新的内部 L2，L3 还须满足趋势、回撤和同波段确认代码条件。"
            "L2 统计覆盖全公式信号，通知筛选单列；候选计数先于交易冷却与换仓判断。"
        ),
        f"价格单位为{spot}。{r['行情说明']} 首根可用日线为 {r['行情首日']}。"
        + " 正股回报采用表中 OHLC 价格比，不计现金分红、交易费和融资。样本尾部未走满的窗口、尚未平仓的组合分别留空。",
        "[择时统计 CSV](择时统计.csv) · [结果与快照校验值](结果.json)",
    ]
    if symbol == "SNDK":
        lines.append(
            "闪迪从 2025 年 2 月 24 日分拆后的正式上市日开始取样。[公司上市公告](https://investor.sandisk.com/news-releases/news-release-details/sandisk-celebrates-nasdaq-listing-after-completing-separation)"
        )
    path.write_text("\n\n".join(lines) + "\n", encoding="utf8")


def rel(target, root):
    return Path(os.path.relpath(target, root)).as_posix().replace(" ", "%20")


def write_summary(root, pairs):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    options = []
    assess = []
    reportlinks = {}
    for path, r in pairs:
        sym = r["标的"]
        reportlinks[sym] = f"[{sym}]({rel(path / '回测与逐笔交易.md', root)})"
        stats = r["择时"]
        counts = r["计数"]
        rows.append(
            [
                reportlinks[sym],
                r["名称"],
                counts["L2"],
                counts["L3"],
                counts["L3簇"],
                "/".join(str(s["完整信号"]) for s in stats),
                *[num(s["信号中位(%)"], "%") for s in stats],
                *[num(s["匹配超额中位(pp)"]) for s in stats],
            ]
        )
        assess.append(
            [
                reportlinks[sym],
                assessment(stats),
                f"[K 线]({rel(path / 'K线回测.html', root)})",
            ]
        )
        if r["期权"]:
            block = [z for z in r["剔除"] if z["口径"] == "期权交易组"]
            rounds = [z for z in r["剔除"] if z["口径"] == "完整交易轮"]
            options.append(
                [
                    reportlinks[sym],
                    counts["开仓"],
                    counts["换入"],
                    block[0]["余下笔数"],
                    block[0]["盈利笔数"],
                    *[
                        f"{num(z['剩余净盈亏($)'])} / {num(z['剩余成本回报(%)'], '%')}"
                        for z in block
                    ],
                    num(block[0]["剩余收益率中位(%)"], "%"),
                    num(rounds[-1]["剩余净盈亏($)"]),
                ]
            )
    results = [r for _, r in pairs]

    def names(items):
        return "、".join(items) if items else "无"

    eligible = [
        r for r in results if all(s["匹配超额中位(pp)"] is not None for s in r["择时"])
    ]
    positive = [
        r["标的"] for r in eligible if all(s["匹配超额中位(pp)"] > 0 for s in r["择时"])
    ]
    neg = [
        r["标的"]
        for r in eligible
        if all(s["匹配超额中位(pp)"] <= 0 for s in r["择时"])
    ]
    opts = [r for r in results if r["期权"]]
    groups = {
        r["标的"]: [z for z in r["剔除"] if z["口径"] == "期权交易组"] for r in opts
    }
    robust = [
        s
        for s, z in groups.items()
        if z[2]["余下笔数"] and z[2]["实际剔除"] == 2 and z[2]["剩余净盈亏($)"] > 0
    ]
    flip = [
        s
        for s, z in groups.items()
        if z[0]["剩余净盈亏($)"] > 0 and z[2]["余下笔数"] and z[2]["剩余净盈亏($)"] <= 0
    ]
    few = [r["标的"] for r in results if r["择时"][-1]["可匹配信号"] < 10]
    lines = [
        "# R1a 跨标的回测汇总",
        f"{len(results)} 个标的采用同一收盘信号引擎。美股样本截至 {opts[0]['末日'] if opts else '—'}，"
        + "港股截至 "
        + next((r["末日"] for r in results if not r["期权"]), "—")
        + "。各标的起点、逐笔成交和可拖动 K 线见下表链接。",
        (
            f"匹配同年同条件的普通日后，三个期限都呈现正超额的有 **{names(positive)}**，三个期限都未出现正超额的有 **{names(neg)}**。"
            f"三周可匹配候选少于 10 个的标的为 {names(few)}。这些结果是样本内描述。"
        ),
        (
            f"在美股期权中，各自去掉净盈利最大的两个信号交易组后仍有正净盈亏的是 **{names(robust)}**。"
            f"原样本盈利、剔除后转为持平或亏损的是 **{names(flip)}**。"
        ),
        "## L3 后的最高涨幅与匹配优势",
        TIMING_METHOD,
        table(
            [
                "标的与报告",
                "名称",
                "L2 日",
                "L3 日",
                "L3 簇",
                "完整数 5/10/15",
                "5 日中位",
                "10 日中位",
                "15 日中位",
                "5 日超额 pp",
                "10 日超额 pp",
                "15 日超额 pp",
            ],
            rows,
        ),
        "## 看涨期权与极端盈利敏感性",
        (
            "金额均为美元，三个盈亏列同时列出净盈亏和累计成本回报。逐笔以同一信号的首仓加补仓为一笔。最右列把轮内换入也并入同一轮后重新排名。"
            "每张期权的单独剔除结果、实际剔除日期及剩余投入均在标的报告中。开仓数含截至样本末日仍持有的交易。"
        ),
        table(
            [
                "标的",
                "首仓成交",
                "轮内换入",
                "已平交易组",
                "盈利组",
                "原样本 $ / 回报",
                "去最大一笔 $ / 回报",
                "去最大两笔 $ / 回报",
                "逐组回报中位",
                "按整轮去两笔 $",
            ],
            options,
        ),
        PRICING,
        "## 分标的判断与图表",
        table(["标的", "匹配对照判断", "交互图"], assess),
    ]
    for r in results:
        if not r["期权"]:
            lines += [
                "## 华虹宏力的正股敏感性",
                (
                    "以次日开盘买入、持至第 15 个交易日收盘为固定持有对照，收益为正股毛回报。"
                    "各窗口最高涨幅与固定持有分别剔除，括号内为剩余笔数。"
                ),
                table(
                    ["正股指标", "原样本", "去最大一笔", "去最大两笔"],
                    stock_rows(r["剔除"]),
                ),
            ]
    lines += [
        "## 复算资料",
        OPTION_METHOD,
        TRIM_METHOD,
        "[逐标的择时数据](跨标的择时.csv) · [所有剔除口径与日期](跨标的盈利剔除.csv)",
    ]
    (root / "汇总.md").write_text("\n\n".join(lines) + "\n", encoding="utf8")
    for name, key in (("跨标的择时", "择时"), ("跨标的盈利剔除", "剔除")):
        pd.DataFrame(
            [{"标的": r["标的"], **v} for r in results for v in r[key]]
        ).to_csv(
            root / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.8f",
        )
