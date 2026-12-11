"""Daily candlesticks with a local price scale for each signal window."""


import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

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
