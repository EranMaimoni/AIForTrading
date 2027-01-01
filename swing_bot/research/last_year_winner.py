"""Buy the S&P 500 stock that rose the most last year, sell at the end of the year. One question of the user, not a strategy of the bot.

The winner of every year is from published lists (membership at the turn of the year); prices are from Yahoo, with dividends.
Close of the last session of the year to the close of the last session of the next one, 2.5$ a trade on 50,000$.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot.prices import fetch

WON = {2001: "NVDA", 2002: "BSX", 2004: "ADSK", 2005: "VLO", 2006: "ATI", 2007: "NOV", 2009: "AMD", 2010: "NFLX", 2011: "CTRA", 2012: "PHM", 2013: "NFLX", 2014: "LUV", 2015: "NFLX", 2016: "NVDA", 2017: "NRG", 2018: "AMD", 2019: "AMD", 2020: "TSLA", 2021: "DVN", 2022: "OXY",
       2023: "NVDA", 2024: "PLTR", 2025: "SNDK"}
START = 2011
names = sorted(set(WON.values()) | {"SPY", "WDC"})
def get(k):
    try:
        b = fetch(k, "2000-12-01", "2026-12-31")
        return k, None if b is None else b["close"] * b["factor"]
    except ConnectionError as e:
        return k, None
with ThreadPoolExecutor(4) as pool:
    P = dict(pool.map(get, names))
print("no prices:", [k for k, v in P.items() if v is None])
last = lambda s, y: s[s.index.year == y].iloc[-1]
rows, path = [], []
for y, k in WON.items():
    s = P[k]
    if s is None or not (s.index.year == y).any() or not (s.index.year == y + 1).any():
        rows.append((y, k, np.nan, np.nan, np.nan, np.nan)); continue
    had = last(s, y) / last(s, y - 1) - 1 if (s.index.year == y - 1).any() else np.nan
    d = s[s.index.year == y + 1] / last(s, y); z = P["SPY"]
    rows.append((y, k, had, d.iloc[-1] - 1, min(d.min() - 1, 0), last(z, y + 1) / last(z, y) - 1))
    if y >= START: path.append(d)
t = pd.DataFrame(rows, columns=["won", "stock", "rose", "next", "low", "spy"]).set_index("won")
print((100 * t[["rose", "next", "low", "spy"]]).round(0).join(t["stock"]).to_string())
q = t.loc[START:].dropna(subset=["next"]); n = len(q)
total = lambda r: float(np.prod(1 + r)); year = lambda r: 100 * (total(r) ** (1 / len(r)) - 1)
print(f"{n} years: {total(q.next):.0f}x, {year(q.next):.1f}% a year | SPY {total(q.spy):.1f}x, {year(q.spy):.1f}% | ahead in {(q.next > q.spy).sum()} of {n} | median {100 * q.next.median():.0f}% against {100 * q.spy.median():.0f}%")
for k in (1, 2, 3, 4, 5):
    w = q.sort_values("next").iloc[:-k]; print(f"without the best {k}: {year(w.next):.1f}% a year, SPY in the same years {year(w.spy):.1f}%")
v, out = 1.0, []
for d in path: out.append(v * d); v = out[-1].iloc[-1]
c = pd.concat(out); dd = c / c.cummax() - 1; print(f"deepest fall {100 * dd.min():.0f}% at {dd.idxmin().date()}")
gap = np.log1p(q.next) - np.log1p(q.spy); print("t of the yearly log gap:", round(gap.mean() / gap.std() * n ** 0.5, 2))
print("50,000$ with 2.5$ a trade:", round(50000 * total(q.next)), round(50000 * total(q.spy)))
