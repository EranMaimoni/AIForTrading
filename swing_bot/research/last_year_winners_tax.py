"""Protocol 30: last year's best S&P 500 stocks, one or five, with a condition on the 200-day average, after Israeli tax.

The lists are who was in the index at the turn of the year, put together from published lists and the yearly gains of the large stocks.
HAND: returns of the next year for companies that no longer trade (price only; a deal at its price). The first fourteen of TOP1 multiply
to 0.0727, the figure another author published for the same years, so the list agrees with that test.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot.prices import fetch

TOP1 = {1997: "DELL", 1998: "DELL", 1999: "QCOM", 2000: "DYN", 2001: "NVDA", 2002: "BSX", 2003: "AV", 2004: "ADSK", 2005: "VLO", 2006: "ATI", 2007: "NOV", 2008: "FDO", 2009: "XL", 2010: "NFLX", 2011: "COG"}
TOP5 = {2012: "PHM S WHR EXPE BAC", 2013: "NFLX BBY MU DAL PBI", 2014: "LUV EA EW AVGO AGN", 2015: "NFLX AMZN ATVI NVDA CVC", 2016: "NVDA OKE FCX NEM AMAT", 2017: "NRG ALGN VRTX WYNN BA", 2018: "AMD ABMD FTNT AAP TRIP",
        2019: "AMD LRCX KLAC TGT CMG", 2020: "TSLA ETSY NVDA PYPL BBWI", 2021: "DVN MRO MRNA FTNT F", 2022: "OXY CEG HES MPC XOM", 2023: "NVDA META RCL BLDR UBER", 2024: "PLTR VST NVDA GEV UAL", 2025: "SNDK WDC MU STX HOOD"}
TOP5 = {y: v.split() for y, v in TOP5.items()}
TOP1 |= {y: v[0] for y, v in TOP5.items()}
WHOLE = {2022: ("CEG", "SLB"), 2024: ("GEV", "AXON"), 2025: ("SNDK", "NEM")}            # a spin-off has no full first year: the next on the list instead (WBD, a hair above NEM, no longer trades)
HAND = {(1997, "DELL"): 2.485, (1998, "DELL"): 0.394, (2000, "DYN"): -0.545, (2003, "AV"): 0.329, (2008, "FDO"): 0.0675, (2009, "XL"): 0.19, (2011, "COG"): 0.31, (2012, "S"): 0.35, (2014, "EA"): 0.462, (2014, "AGN"): 0.13, (2015, "ATVI"): -0.06, (2015, "CVC"): 0.10,
        (2018, "ABMD"): -0.475, (2021, "MRO"): 0.67, (2022, "HES"): 0.03}
CAPITAL, FEE, TAX = 50000.0, 2.5, 0.25

names = {k for v in TOP5.values() for k in v} | set(TOP1.values()) | {b for _, b in WHOLE.values()} | {"SPY"}
def get(k):
    for _ in range(3):
        try:
            return k, fetch(k, "1996-06-01", "2026-12-31")
        except ConnectionError:
            pass
    return k, None
with ThreadPoolExecutor(6) as pool:
    B = dict(pool.map(get, sorted(names - {k for _, k in HAND if k not in ("DELL", "HES")} - {"DELL", "HES"})))
last = lambda s, y: s[s.index.year == y].iloc[-1]
adj = {k: b["close"] * b["factor"] for k, b in B.items() if b is not None}
def after(y, k):
    return HAND[y, k] if (y, k) in HAND else float(last(adj[k], y + 1) / last(adj[k], y) - 1)

need = {(y, k) for y, v in TOP5.items() for k in v} | {(y, b) for y, (_, b) in WHOLE.items()} | set(TOP1.items())
gone = [x for x in need if x not in HAND and (x[1] not in adj or not {x[0], x[0] + 1} <= set(adj[x[1]].index.year))]
if gone: sys.exit(f"no prices: {sorted(gone)}")
spy, px = B["SPY"], None
split = spy["split"][::-1].cumprod()[::-1].shift(-1).fillna(1)
px = spy["close"] / split
above = {y: bool(last(px, y) > px[px.index.year <= y].tail(200).mean()) for y in range(1997, 2027)}
plain, full = {y: last(px, y + 1) / last(px, y) - 1 for y in range(1997, 2026)}, {y: last(adj["SPY"], y + 1) / last(adj["SPY"], y) - 1 for y in range(1997, 2026)}
index = {y: plain[y] + 0.85 * (full[y] - plain[y]) for y in plain}                  # the Irish fund: 15% is taken from the dividend

def run(years, picks, filtered, taxed=True, skip=()):
    """Value at the end after all tax, and the value at every year end as if everything were sold."""
    v, basis, loss, where, path = CAPITAL, CAPITAL, 0.0, "cash", []
    t = TAX if taxed else 0.0
    def sell(v, basis, loss):
        gain = v - basis
        if gain <= 0: return v, loss - gain
        use = min(gain, loss)
        return v - t * (gain - use), loss - use
    for y in years:
        stocks = picks is not None and (above[y] or not filtered) and y not in skip
        if where == "index" and stocks:
            v, loss = sell(v - FEE, basis, loss)
        if stocks:
            got = sum(0.2 * (v - 5 * FEE) * (1 + after(y, k)) for k in picks[y]) if isinstance(picks[y], list) else (v - FEE) * (1 + after(y, picks[y]))
            v, loss = sell(got - FEE * (len(picks[y]) if isinstance(picks[y], list) else 1), v, loss)
            where = "cash"
        else:
            if where != "index": basis, where = v, "index"
            v *= 1 + index[y]
        path.append(sell(v, basis, loss)[0] if where == "index" else v)
    return path[-1], [CAPITAL] + path

def show(title, years, sets):
    print(f"\n{title}, {len(years)} years, in stocks with the condition: {sum(above[y] for y in years)}")
    for name, picks, filtered in [("index", None, False)] + [(f"{n}{' + 200' if f else ''}", p, f) for n, p in sets for f in (False, True)]:
        end, path = run(years, picks, filtered); gross, _ = run(years, picks, filtered, taxed=False)
        p = np.array(path); dd = (p / np.maximum.accumulate(p) - 1).min(); each = p[1:] / p[:-1]
        text = f"{name:20} {end:12,.0f}$ {100 * ((end / CAPITAL) ** (1 / len(years)) - 1):6.1f}% a year after tax | {100 * ((gross / CAPITAL) ** (1 / len(years)) - 1):6.1f}% before | worst year-end fall {100 * dd:4.0f}%"
        if picks is not None:
            r = {y: np.mean([after(y, k) for k in np.atleast_1d(picks[y])]) - index[y] for y in years if above[y] or not filtered}
            best = sorted(r, key=r.get)[::-1]; cut = [run(years, picks, filtered, skip=best[:k])[0] for k in (1, 2, 3)]
            rate = [100 * ((x / CAPITAL) ** (1 / len(years)) - 1) for x in cut]
            text += f" | with the index in the best 1, 2, 3 years: {rate[0]:.1f}, {rate[1]:.1f}, {rate[2]:.1f} | ahead in {sum(x > 0 for x in r.values())} of {len(r)}"
        print(text)

print("first 14 picks multiply to", round(float(np.prod([1 + (HAND.get((y, k)) if (y, k) in HAND else last(B[k]['close'] / B[k]['split'][::-1].cumprod()[::-1].shift(-1).fillna(1), y + 1) / last(B[k]['close'] / B[k]['split'][::-1].cumprod()[::-1].shift(-1).fillna(1), y) - 1) for y, k in TOP1.items() if y <= 2010])), 4))
print("year: above the average? best one, next year, index")
for y in range(1997, 2026):
    print(y, "yes" if above[y] else "NO ", f"{TOP1[y]:5}{100 * after(y, TOP1[y]):5.0f}% | five {100 * np.mean([after(y, k) for k in TOP5[y]]):4.0f}% " + " ".join(f"{k}{100 * after(y, k):+.0f}" for k in TOP5[y]) if y in TOP5 else f"{TOP1[y]:5}{100 * after(y, TOP1[y]):5.0f}%", f"| index {100 * index[y]:.0f}%")
print("the end of 2026: above the average?", above[2026])
show("1998-2026", list(range(1997, 2026)), [("best one", TOP1)])
show("1998-2011", list(range(1997, 2011)), [("best one", TOP1)])
whole = {y: [WHOLE[y][1] if y in WHOLE and k == WHOLE[y][0] else k for k in v] for y, v in TOP5.items()}
show("2013-2026", list(range(2012, 2026)), [("best one", TOP1), ("five", TOP5), ("five, no spin-offs", whole)])
