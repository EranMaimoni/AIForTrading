"""Protocol 32: selling last year's winners before September, the 200-day condition every month, and how long it takes to know.

    python research/last_year_winners_september.py PRICES     PRICES: dead_ohlcv.parquet, daily prices of companies that no longer trade
"""
import contextlib
import io
import sys

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import last_year_winners_tax as W
from bot.prices import fetch

CAPITAL, FEE, COST, TAX = W.CAPITAL, W.FEE, 0.0005, W.TAX
month = lambda s: s.groupby(s.index.to_period("M")).last()
M = {k: month(s) for k, s in W.adj.items()}
dead = pd.read_parquet(sys.argv[1]); dead.index = pd.DatetimeIndex(dead["date"])
for k in ("ABMD", "MRO", "HES"):
    M[k] = month(dead[dead["sym"] == k]["c"].astype(float))
# Month ends typed by hand as value of 1 at the start of the year: published closes where known, a line between them elsewhere.
# After a takeover the money waits at the price of the deal.
def line(points):
    return np.interp(np.arange(1, 13), [0, *points], [1, *points.values()])
PATH = {(2012, "S"): line({7: 1.35, 12: 1.35}), (2014, "AGN"): line({3: 1.13, 12: 1.13}), (2015, "CVC"): line({6: 1.10, 12: 1.10}),
        (2014, "EA"): np.array([54.86, 57.18, 58.815, 58.09, 62.755, 66.5, 71.55, 66.15, 67.75, 72.07, 67.79, 68.72]) / 47.015,
        (2015, "ATVI"): np.array([34.82, 31.67, 33.84, 34.47, 39.26, 39.63, 40.16, 41.37, 44.30, 43.17, 36.61, 36.11]) / 38.71}
def months(y, k):
    """The twelve monthly returns of the pick of year y in the year after it."""
    if (y, k) in PATH:
        v = np.r_[1, PATH[y, k]]
    else:
        v = M[k].reindex(pd.period_range(f"{y}-12", f"{y + 1}-12", freq="M")).ffill().to_numpy()
    assert np.isfinite(v).all(), (y, k)
    return v[1:] / v[:-1] - 1

px = month(W.px); full = month(W.adj["SPY"]).pct_change(); plain = px.pct_change(); spy = plain + 0.85 * (full - plain)
over = month(W.px) > month(W.px.rolling(200).mean())
YEARS = list(range(2012, 2026))
R = {y: np.array([months(y, k) for k in W.TOP5[y]]) for y in YEARS}
I = {y: spy[str(y + 1)].to_numpy() for y in YEARS}
ABOVE = {y: over.reindex(pd.period_range(f"{y}-12", f"{y + 1}-11", freq="M")).to_numpy() for y in YEARS}
PLANS = {"hold to December": lambda y: np.ones(12, bool), "out after August": lambda y: np.arange(12) < 8, "out only in September": lambda y: np.arange(12) != 8,
         "out after September": lambda y: np.arange(12) < 9, "+200, once a year": lambda y: np.full(12, ABOVE[y][0]), "+200, every month": lambda y: ABOVE[y]}

def go(n, plan, years=YEARS):
    """Value at every year end after tax, the returns of the years before tax, and the worst fall at month ends."""
    v, basis, loss, path, year, peak, fall, orders = CAPITAL, CAPITAL, 0.0, [], [], CAPITAL, 0.0, 0
    for y in years:
        inside, start, part, was = plan(y), v, None, False
        for m in range(12):
            if inside[m] and not was:
                part = np.full(n, (v * (1 - COST) - FEE * n) / n); orders += n
            if was and not inside[m]:
                v = v * (1 - COST) - FEE * n; orders += n
            if inside[m]:
                part = part * (1 + R[y][:n, m]); v = part.sum()
            else:
                v *= 1 + I[y][m]
            was = inside[m]; peak = max(peak, v); fall = min(fall, v / peak - 1)
        if was:
            v = v * (1 - COST) - FEE * n; orders += n
        year.append(v / start - 1)
        if inside.any():
            gain = v - basis; use = min(max(gain, 0), loss)
            loss = loss - use if gain > 0 else loss - gain
            v -= TAX * max(gain - use, 0); basis = v
        path.append(v)
    gain = max(v - basis - loss, 0)
    return v - TAX * gain, np.array(year), fall, orders

rate = lambda end, n: 100 * ((end / CAPITAL) ** (1 / n) - 1)
def t(x):
    x = x[np.abs(x) > 1e-3] if (np.abs(x) > 1e-3).sum() > 2 else x
    return x.mean() / x.std(ddof=1) * len(x) ** 0.5

if __name__ == "__main__":
    g = fetch("^GSPC", "1950-01-01", "2026-12-31")["close"]; q = month(g).pct_change().dropna(); by = q.groupby(q.index.month)
    print("S&P 500 from 1950, average month %:", {m: round(100 * v, 2) for m, v in by.mean().items()})
    s = q[q.index.month == 9]; o = q[q.index.month != 9]
    print(f"September: {100 * s.mean():.2f}%, rose in {(s > 0).sum()} of {len(s)}; from 2013: {100 * s['2013':].mean():.2f}%, rose in {(s['2013':] > 0).sum()} of {len(s['2013':])}; t against the other months {(s.mean() - o.mean()) / (s.var() / len(s) + o.var() / len(o)) ** 0.5:.2f}")
    for n in (1, 3, 5):
        a = np.array([R[y][:n].mean(0) for y in YEARS]); i = np.array([I[y] for y in YEARS]); quarter = lambda z: np.prod(1 + z[:, 9:], 1) - 1
        print(f"\n{n}: September of the winners {100 * a[:, 8].mean():+.1f}% (rose in {(a[:, 8] > 0).sum()} of 14), index {100 * i[:, 8].mean():+.1f}% | October to December {100 * quarter(a).mean():+.1f}%, index {100 * quarter(i).mean():+.1f}% | each month " + " ".join(f"{100 * x:+.1f}" for x in a.mean(0)))
        base = go(n, PLANS["hold to December"])[1]; old = go(n, PLANS["+200, once a year"])[1]
        for name, plan in PLANS.items():
            end, year, fall, orders = go(n, plan); ref = old if name == "+200, every month" else base; d = np.log1p(year) - np.log1p(ref)
            first, second = rate(go(n, plan, YEARS[:7])[0], 7), rate(go(n, plan, YEARS[7:])[0], 7)
            print(f"  {name:24}{rate(end, 14):6.1f}% a year after tax | 2013-19 {first:5.1f}%, 2020-26 {second:5.1f}% | worst fall at month ends {100 * fall:4.0f}% | orders {orders:4} | better in {(d > 1e-3).sum()} years, worse in {(d < -1e-3).sum()}, t {t(d) if (np.abs(d) > 1e-3).sum() > 2 else float('nan'):5.2f}")
    print("\nout of stocks by the monthly condition:", {y + 1: int((~ABOVE[y]).sum()) for y in YEARS if (~ABOVE[y]).any()})

    # How long it takes to know.
    rng = np.random.default_rng(1)
    for n in (1, 3, 5):
        d = np.log1p(go(n, PLANS["hold to December"])[1]) - np.log1p(np.array([np.prod(1 + I[y]) - 1 for y in YEARS])); mu, sd = d.mean(), d.std(ddof=1)
        print(f"{n}: ahead of the index by {100 * mu:.0f}% a year (log), spread {100 * sd:.0f}%, ahead in {(d > 0).sum()} of 14 | years until t = 2: " + ", ".join(f"{name} {int(np.ceil((2 * sd / (mu * f)) ** 2))}" for name, f in (("as in the past", 1), ("half", 0.5), ("quarter", 0.25))))
    # the user's rule on the single best stock from 1998, before tax on both sides: 1,000 more after every year ahead of the index
    a, b = np.array([W.after(y, W.TOP1[y]) for y in range(1997, 2026)]), np.array([W.index[y] for y in range(1997, 2026)])
    print("\nbest one, 1998-2026: ahead in", (a > b).sum(), "of 29 | after a year ahead, ahead again in", ((a > b)[1:] & (a > b)[:-1]).sum(), "of", (a > b)[:-1].sum(), "| after a year behind, ahead in", ((a > b)[1:] & ~(a > b)[:-1]).sum(), "of", (~(a > b)[:-1]).sum())
    rows = []
    for s in range(0, 20):
        v = w = paid = 0.0; low = 9.0
        for j in range(s, 29):
            if j > s and a[j - 1] > b[j - 1]:
                v, w, paid = v + 1000, w + 1000, paid + 1000
            v, w = v * (1 + a[j]), w * (1 + b[j])
            if paid: low = min(low, v / paid)
            if j == s + 9: ten = (v, w, paid)
        rows.append((1998 + s, *ten, low, v, w, paid))
    r = pd.DataFrame(rows, columns=["start", "after ten years", "index", "paid", "lowest value over paid", "end 2026", "index end", "paid end"]).round(2); print(r.to_string(index=False))
    print("after ten years ahead of the same payments in the index:", (r["after ten years"] > r["index"]).sum(), "of 20; below the money paid:", (r["after ten years"] < r["paid"]).sum())
