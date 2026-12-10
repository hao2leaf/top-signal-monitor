"""Daily candlesticks with a local price scale for each signal window."""

import json
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from plotly.subplots import make_subplots

UP, DOWN = "#bc575a", "#348475"
PASS, FAIL, REBOUND = "#ad5707", "#926644", "#245fab"
MA = "#697a91"


def signal_style(s):
    if s["level"] == 3:
        return "L3 回调观察", REBOUND, "triangle-up"
    if s["screen"]:
        return "L2 · 筛选通过", PASS, "triangle-down"
    return "L2 · 筛选未通过", FAIL, "triangle-down-open"


def _static_chart(frame, signals, path):
    sample = frame.tail(60)
    x = np.arange(len(sample))
    # Windows and Linux support different CJK families. All labels have an English fallback.
    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next(
        (
            f
            for f in (
                "Microsoft YaHei",
                "Noto Sans CJK SC",
                "Noto Sans CJK JP",
                "SimHei",
            )
            if f in available
        ),
        None,
    )
    with plt.rc_context(
        {"font.family": cjk or "DejaVu Sans", "axes.unicode_minus": False}
    ):
        fig, (ax, vol) = plt.subplots(
            2,
            1,
            figsize=(16, 8.6),
            sharex=True,
            gridspec_kw={"height_ratios": [4.4, 1], "hspace": 0.08},
        )
        fig.subplots_adjust(left=0.065, right=0.985, top=0.84, bottom=0.10)
        fig.suptitle(
            "MRNA  ·  最近 60 个交易日"
            if cjk
            else "MRNA  |  Latest 60 trading sessions",
            x=0.065,
            y=0.975,
            ha="left",
            size=22,
            weight="bold",
            color="#192a3d",
        )
        fig.text(
            0.065,
            0.904,
            f"{sample.index[0]:%Y-%m-%d}   —   {sample.index[-1]:%Y-%m-%d}",
            size=11,
            color="#445970",
        )
        rising = sample.Close >= sample.Open
        colors = np.where(rising, UP, DOWN)
        span = max(sample.High.max() - sample.Low.min(), sample.Close.iloc[-1] * 0.01)
        ax.vlines(x, sample.Low, sample.High, colors=colors, linewidth=1.1)
        for i, (o, c) in enumerate(zip(sample.Open, sample.Close)):
            h = max(abs(c - o), span * 0.002)
            ax.add_patch(
                Rectangle(
                    (i - 0.31, (c + o - h) / 2), 0.62, h, color=colors[i], linewidth=0.5
                )
            )
        ax.plot(x, sample.sma20, color=MA, linewidth=1.3)
        vol.bar(x, sample.Volume / 1e6, color=colors, width=0.62, alpha=0.77)
        labels = {2: [], 3: []}
        for s in signals:
            if s["date"] not in sample.index:
                continue
            i = sample.index.get_loc(s["date"])
            level = s["level"]
            direction = 1 if level == 2 else -1
            _, color, _ = signal_style(s)
            wick = (sample.High if level == 2 else sample.Low).iat[i]
            anchor = wick + direction * 0.030 * span
            label = anchor + direction * 0.042 * span
            while any(
                abs(i - j) < 4 and abs(label - y) < 0.056 * span
                for j, y in labels[level]
            ):
                label += direction * 0.059 * span
            labels[level].append((i, label))
            ax.scatter(
                [i],
                [anchor],
                marker="v" if level == 2 else "^",
                s=58,
                facecolors="white" if level == 2 and not s["screen"] else color,
                edgecolors=color,
                linewidth=1.4,
                zorder=5,
            )
            if abs(label - anchor) > 0.05 * span:
                ax.plot([i, i], [anchor, label], color=color, linewidth=0.65)
            ax.text(
                i,
                label,
                "·".join(s["signals"]),
                color=color,
                fontsize=9,
                weight="bold",
                ha="center",
                va="bottom" if level == 2 else "top",
                zorder=6,
            )
        bottom = (
            min([sample.Low.min(), sample.sma20.min(), *[y for _, y in labels[3]]])
            - 0.08 * span
        )
        top = (
            max([sample.High.max(), sample.sma20.max(), *[y for _, y in labels[2]]])
            + 0.09 * span
        )
        ax.set_ylim(bottom, top)
        legend = [
            Line2D([], [], color=MA, label="SMA20"),
            Line2D(
                [],
                [],
                marker="v",
                color=PASS,
                ls="",
                label="L2 筛选通过" if cjk else "L2 screen passed",
            ),
            Line2D(
                [],
                [],
                marker="v",
                mfc="white",
                color=FAIL,
                ls="",
                label="L2 筛选未通过" if cjk else "L2 screen missed",
            ),
            Line2D(
                [],
                [],
                marker="^",
                color=REBOUND,
                ls="",
                label="L3 回调观察" if cjk else "L3 rebound",
            ),
        ]
        ax.legend(
            handles=legend,
            ncol=4,
            loc="lower right",
            bbox_to_anchor=(1, 1.02),
            frameon=False,
        )
        ax.set_ylabel("股价（美元）" if cjk else "Price (USD)")
        vol.set_ylabel("成交量（百万股）" if cjk else "Volume (M)")
        vol.set_xlim(-1.2, len(x) + 0.2)
        ticks = np.unique(np.linspace(0, len(x) - 1, min(9, len(x)), dtype=int))
        vol.set_xticks(ticks, [sample.index[i].strftime("%m/%d") for i in ticks])
        for axis in (ax, vol):
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#e3e8ed", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#c2cdd7")
            axis.tick_params(colors="#42576b", length=3)
        fig.savefig(path, dpi=155, facecolor="white")
        plt.close(fig)


CHART_JS = """
const chart = document.getElementById('prices'), sel = document.getElementById('signal');
const dates = __DATES__, signalDays = __SIGNALS__, trades = __TRADES__;
const detail = document.getElementById('detail');
const ohlc = chart.data[0], volume = chart.data[2].y, sma = chart.data[1].y;
const last = dates.length - 1;
function fit(a, b) {
    const lo = Math.max(0, Math.min(last, Math.ceil(a)));
    const hi = Math.max(lo, Math.min(last, Math.floor(b)));
    const visibleMA = sma.slice(lo, hi + 1).filter(Number.isFinite);
    const low = Math.min(...ohlc.low.slice(lo, hi + 1), ...visibleMA);
    const high = Math.max(...ohlc.high.slice(lo, hi + 1), ...visibleMA);
    const pad = Math.max((high - low) * 0.13, high * 0.005);
    const n = Math.min(hi - lo + 1, chart.clientWidth < 650 ? 4 : 9);
    const ticks = Array.from({length:n}, (_,i) => lo + Math.round(i*(hi-lo)/Math.max(n-1,1)));
    return {'yaxis.range':[Math.max(0,low-pad), high+pad],
            'yaxis2.range':[0, Math.max(...volume.slice(lo,hi+1))*1.12 || 1],
            'xaxis2.tickvals':ticks,'xaxis2.ticktext':ticks.map(i => dates[i])};
}
function show(first, end, shapes=[]) {
    const a=Math.max(0,first)-0.8, b=Math.min(last,end)+0.8;
    return Plotly.relayout(chart, {...fit(a,b),shapes,'xaxis.range':[a,b],'xaxis2.range':[a,b]});
}
function locate(pos) {
    if(pos < 0 || pos >= signalDays.length) return;
    sel.value=String(pos);
    const i=signalDays[pos];
    const day=dates[i], rows=trades[day] || [];
    const pieces=['信号收盘 '+day];
    if(rows.length) {
        pieces.push(rows[0].entry ? '买入 '+rows[0].entry+' 开盘' : '等待入场');
        for(const row of rows) {
            const label=row.otm===0 ? '平值' : '虚值 '+Number((row.otm*100).toFixed(2))+'%';
            pieces.push(row.exit ? label+' '+row.exit+' 平仓（'+(row.roi>0?'+':'')+(100*row.roi).toFixed(1)+'%）' : label+' 待平仓');
        }
    }
    detail.textContent=pieces.join('　·　');
    const shapes=[{type:'rect',xref:'x',yref:'y domain',x0:i-0.55,x1:i+0.55,y0:0,y1:1,
                   line:{width:0},fillcolor:'rgba(68,102,146,0.15)',layer:'below'}];
    return show(i-25,i+20,shapes);
}
function overview(first,end) {
    sel.value=''; detail.textContent=''; return show(first,end);
}
sel.onchange=() => sel.value==='' ? overview(last-59,last) : locate(Number(sel.value));
document.getElementById('previous').onclick=() => locate(sel.value==='' ? signalDays.length-1 : Number(sel.value)-1);
document.getElementById('next').onclick=() => locate(sel.value==='' ? 0 : Number(sel.value)+1);
document.getElementById('recent').onclick=() => overview(last-59,last);
document.getElementById('all').onclick=() => overview(0,last);
chart.on('plotly_relayout', change => {
    for(const name of ['xaxis','xaxis2']) {
        if(change[name+'.autorange']) { overview(0,last); return; }
        const range=change[name+'.range'] || [change[name+'.range[0]'], change[name+'.range[1]']];
        if(range.every(Number.isFinite)) { Plotly.relayout(chart,fit(...range)); return; }
    }
});
show(last-59,last);
"""


def write_charts(frame, signals, primary_trades, html_path, png_path):
    _static_chart(frame, signals, png_path)
    dates = frame.index.strftime("%Y-%m-%d").tolist()
    x = list(range(len(frame)))
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.82, 0.18],
    )
    candle_hover = [
        f"{day}<br>开 {o:.2f}　高 {h:.2f}<br>低 {lo:.2f}　收 {c:.2f} 美元"
        for day, o, h, lo, c in zip(
            dates, frame.Open, frame.High, frame.Low, frame.Close
        )
    ]
    fig.add_trace(
        go.Candlestick(
            x=x,
            open=frame.Open.tolist(),
            high=frame.High.tolist(),
            low=frame.Low.tolist(),
            close=frame.Close.tolist(),
            name="日 K 线",
            increasing_line_color=UP,
            decreasing_line_color=DOWN,
            hovertext=candle_hover,
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=frame.sma20.tolist(),
            mode="lines",
            name="SMA20",
            line={"color": MA, "width": 1.3},
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x,
            y=(frame.Volume / 1e6).tolist(),
            marker_color=np.where(frame.Close >= frame.Open, UP, DOWN).tolist(),
            name="成交量",
            showlegend=False,
            customdata=dates,
            hovertemplate="%{customdata}<br>成交量 %{y:.2f} 百万股<extra></extra>",
        ),
        row=2,
        col=1,
    )
    by_day = {}
    for level, passed in ((2, True), (2, False), (3, None)):
        group = [s for s in signals if s["level"] == level and s["screen"] == passed]
        if not group:
            continue
        name, color, symbol = signal_style(group[0])
        idx = [frame.index.get_loc(s["date"]) for s in group]
        prices = (frame.High if level == 2 else frame.Low).iloc[idx]
        hover = []
        for s, i in zip(group, idx):
            codes = "/".join(s["signals"])
            hover.append(f"{s['date']}　{name}<br>{codes}　收盘 ${s['price']:.2f}")
            by_day.setdefault(i, []).append(f"L{level} {codes}")
        fig.add_trace(
            go.Scatter(
                x=idx,
                y=prices.tolist(),
                mode="markers",
                name=name,
                marker={
                    "color": color,
                    "symbol": symbol,
                    "size": 12,
                    "line": {"width": 1.4, "color": color},
                },
                text=hover,
                hoverinfo="text",
            ),
            row=1,
            col=1,
        )
    fig.update_layout(
        template="plotly_white",
        margin={"t": 50, "r": 18, "l": 68, "b": 52},
        font={"family": "Microsoft YaHei, Arial, sans-serif", "color": "#263c50"},
        dragmode="pan",
        bargap=0.22,
        legend={"orientation": "h", "y": 1.07},
    )
    fig.update_xaxes(rangeslider_visible=False, showgrid=False)
    fig.update_yaxes(title_text="股价（美元）", fixedrange=True, row=1, col=1)
    fig.update_yaxes(title_text="百万股", fixedrange=True, row=2, col=1)
    idx = sorted(by_day)
    options = "".join(
        f'<option value="{k}">{dates[i]} · {escape(" / ".join(by_day[i]))}</option>'
        for k, i in reversed(list(enumerate(idx)))
    )
    trade_fields = ["entry", "exit", "roi", "otm"]
    details = {
        day: json.loads(group[trade_fields].to_json(orient="records"))
        for day, group in primary_trades.groupby("signal")
    }
    script = (
        CHART_JS.replace("__DATES__", json.dumps(dates))
        .replace("__SIGNALS__", json.dumps(idx))
        .replace("__TRADES__", json.dumps(details, allow_nan=False))
    )
    plot = fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        div_id="prices",
        default_height="100%",
        post_script=script,
        config={
            "responsive": True,
            "scrollZoom": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
        },
    )
    html = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MRNA 信号 K 线</title>
<style>
* {box-sizing:border-box} body {max-width:1700px;margin:0 auto;padding:20px clamp(8px,3vw,48px);
font:15px/1.45 "Microsoft YaHei",system-ui,sans-serif;color:#183148}
h1 {font-size:26px;margin:0 0 12px} nav {display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select,button {font:inherit;color:inherit;background:white;border:1px solid #bccbd6;border-radius:5px;padding:6px 11px}
button {cursor:pointer} button:hover {background:#f1f5f8} main {height:clamp(420px,76vh,900px);margin-top:8px}
main>div{height:100%;width:100%} #detail{color:#384f67;margin:8px 0 0}
#detail:empty{display:none}
@media(max-width:650px){body{padding:10px 2px}nav,h1{padding-left:8px}h1{font-size:20px}select{max-width:95vw}}
</style><h1>MRNA 日线与收盘信号</h1><nav><label for="signal">跳到信号</label>
<select id="signal"><option value="">选择日期</option>__OPTIONS__</select>
<button id="previous">上个信号</button><button id="next">下个信号</button>
<button id="recent">最近 60 日</button><button id="all">全部</button></nav><p id="detail" aria-live="polite"></p><main>__PLOT__</main></html>"""
    Path(html_path).write_text(
        html.replace("__OPTIONS__", options).replace("__PLOT__", plot), encoding="utf8"
    )
