"""The chart of the daily report: the bot against the S&P 500 and other indexes since the start, in percent."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BOT, SPY, NASDAQ, WORLD, INK, MUTED, GRID = "#257de0", "#f47230", "#6b2fa8", "#12a07c", "#191919", "#666666", "#e7e7e7"


def draw(folder: Path, note: str = "", yard: list[tuple[str, list[float]]] = ()) -> Path | None:
    """`yard`: [(name, worth at every close)] of other indexes, from yardsticks.py."""
    path = folder / "equity.csv"
    if not path.exists():
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    e = pd.read_csv(path)
    grow = lambda c: [0.0] + list(100 * ((1 + e[c] / 100).cumprod() - 1))
    bot, spy = grow("trader_day_pct"), grow("spy_day_pct")
    x = range(len(bot))
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=200)
    ax.axhline(0, color=MUTED, lw=0.8)
    mark = {"marker": "o", "ms": 5} if len(e) <= 10 else {}
    ax.plot(x, spy, color=SPY, lw=2, solid_capstyle="round", **mark)
    ax.plot(x, bot, color=BOT, lw=2, solid_capstyle="round", **mark)
    lines = [("הבוט", bot, BOT), ("S&P 500", spy, SPY)]
    for (name, worth), colour, dash in zip(yard, (NASDAQ, WORLD), ((0, (6, 2)), (0, (1.5, 1.5)))):
        if len(worth) == len(e):
            lines.append((name, [0.0] + [100 * (v / 5e4 - 1) for v in worth], colour))
            ax.plot(x, lines[-1][1], color=colour, lw=1.5, ls=dash, zorder=1.5, **mark)
    every = [v for _, q, _ in lines for v in q]
    top, bottom = max(every), min(every)
    room = max(top - bottom, 0.5)
    ax.set_ylim(bottom - 0.12 * room, top + 0.12 * room)
    least, ends = 0.13 * 1.24 * room, sorted(([q[-1], q[-1], name, colour] for name, q, colour in lines), key=lambda z: z[0])      # the names stand beside the ends of the lines, never on each other
    middle = sum(z[0] for z in ends) / len(ends)
    for low, high in zip(ends, ends[1:]):
        high[0] = max(high[0], low[0] + least)
    shift = middle - sum(z[0] for z in ends) / len(ends)
    shift += max(0, bottom - 0.08 * room - ends[0][0] - shift) - max(0, ends[-1][0] + shift - top - 0.08 * room)
    for y, value, name, colour in ends:
        ax.annotate("●", (1.01, y + shift), xycoords=("axes fraction", "data"), color=colour, fontsize=9, va="center")
        ax.annotate(f"{name}\n\u200e{value:+.2f}%", (1.04, y + shift), xycoords=("axes fraction", "data"), color=INK, fontsize=10, va="center")
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    days = [""] + list(e["date"])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "/".join(str(int(p)) for p in reversed(days[int(v)].split("-")[1:])) if 0 < v < len(days) and v == int(v) else ("התחלה" if v == 0 else "")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    gap = bot[-1] - spy[-1]
    title = "הבוט והמדד צמודים" if abs(gap) < 0.05 else f"הבוט {'מוביל' if gap > 0 else 'מפגר'} ב-{abs(gap):.2f}% {'על' if gap > 0 else 'אחרי'} S&P 500"
    fig.text(0.98, 0.95, title, ha="right", va="top", fontsize=14, color=INK, weight="bold")
    fig.text(0.98, 0.875, note or f"תשואה מצטברת מההתחלה, חשבון נייר, {'יום מסחר אחד' if len(e) == 1 else f'{len(e)} ימי מסחר'}", ha="right", va="top", fontsize=9.5, color=MUTED)
    fig.subplots_adjust(left=0.08, right=0.83, top=0.79, bottom=0.09)
    out = folder / "chart.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out
