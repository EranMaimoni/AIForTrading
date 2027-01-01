"""Protocol 40: every combination of the parts of the winners bots, always three stocks. Writes state/league/combinations.json for the page.

    python winners_combinations.py DATA_A DATA_B DEAD
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import winners_risk as R
import winners_risk_papers as P

RECENT, SINCE, K = 0.7, 2017, 3
PARTS = {"stock": ("hold", "own"), "market": ("none", "year", "month"), "dates": (1, 4), "size": ("equal", "target"), "beside": ("none", "index", "gold")}
LIVE = {("hold", "none", 1, "equal", "none"): "top3", ("hold", "year", 1, "equal", "none"): "top3_200", ("own", "none", 1, "equal", "none"): "top3_own", ("own", "none", 1, "equal", "index"): "top3_half", ("own", "none", 1, "equal", "gold"): "top3_gold",
        ("own", "none", 1, "target", "none"): "top3_target", ("own", "month", 1, "equal", "none"): "top3_bear", ("own", "none", 4, "equal", "none"): "top3_four", ("own", "year", 4, "equal", "none"): "top3_four_200", ("own", "year", 4, "target", "none"): "top3_calm"}


def one(d, stock, market, size, index):
    """Growth a day of every list, all the money in the three stocks."""
    b, e = R.first(d, K), P.parked(d, *P.GUARD) if market == "month" else d
    kw = {"target": 0.4 if size == "target" else 0.0} | ({"own": True, "both": stock == "own", "market": stock == "hold"} if market == "month" else {"own": stock == "own"})
    g = R.play(e, b, **kw)[0]
    return np.where(d.up[:, :1], g, index) if market == "year" else g


def beside(g, what, index, bonds, gold):
    return g if what == "none" else P.blend([(0.5, g), (0.5, index)] if what == "index" else [(0.5, g), (0.25, bonds), (0.25, gold)])


if __name__ == "__main__":
    parts = [R.load(sys.argv[1], "1996-01-01", "2018-01-31"), R.load(sys.argv[2], "2018-02-01", "2026-12-31", unfinished=5)]; W = P.Whole(parts); true = R.true_lists(sys.argv[3])
    around = lambda d: (R.Lines(d, 12).index, P.growth(d, P.BOND), P.growth(d, P.GOLD)); near = [around(d) for d in parts]; near_true = around(true)
    C, T = {}, {}
    for stock, market, size in itertools.product(PARTS["stock"], PARTS["market"], PARTS["size"]):
        g, h = [one(d, stock, market, size, a[0]) for d, a in zip(parts, near)], one(true, stock, market, size, near_true[0])
        for what in PARTS["beside"]:
            c = W.calendar(np.concatenate([beside(x, what, *a) for x, a in zip(g, near)])).loc["1997":]; C[stock, market, 1, size, what] = c; T[stock, market, 1, size, what] = beside(h, what, *near_true)[SINCE - 2013:].ravel()
            C[stock, market, 4, size, what] = pd.DataFrame({s: P.split(c, [s, s + 3, s + 6, s + 9]) for s in range(3)})
    index = W.calendar(W.index).loc["1997":]; mix = {m: W.calendar(np.concatenate([R.play(d, R.first(d, K), own=True, size=m)[0] for d in parts])).loc["1997":] for m in np.arange(0, 1.01, 0.05)}
    t = index.index; years = np.arange(t[0].year, t[-1].year + 1); new = years >= SINCE; weight = np.where(new, RECENT / new.sum(), (1 - RECENT) / (~new).sum()); effective = 1 / (weight ** 2).sum()
    yearly = lambda c: np.log(c).groupby(t.year).sum().mean(axis=1).to_numpy(); vol = lambda c: (weight @ (np.log(c) ** 2).groupby(t.year).mean().mean(axis=1).to_numpy() * 252) ** 0.5
    fall = lambda c: 100 * np.median([((w := x.cumprod()) / w.cummax() - 1).min() for _, x in c.items()]); rate = lambda c: 100 * (np.median([x.prod() ** (252 / len(x)) for _, x in c.items()]) - 1)
    def score(d): m = weight @ d; return 100 * m, m / (weight @ (d - m) ** 2 / (effective - 1)) ** 0.5 if np.abs(d).max() > 1e-9 else 0.0
    def net(c, share):
        x, i = (q.loc[str(SINCE):].groupby(q.loc[str(SINCE):].index.year).prod() for q in (c, index)); return 100 * (np.median([P.after_tax(x[s].to_numpy(), i.iloc[:, 0].to_numpy(), share) for s in x]) ** (1 / len(x)) - 1)
    levels, ys, base = {m: vol(c) for m, c in mix.items()}, {m: yearly(c) for m, c in mix.items()}, yearly(index)
    def row(c, share=1):
        y, v = yearly(c), vol(c); m = min(levels, key=lambda q: abs(levels[q] - v)); d = y - ys[m]; last = c.loc[str(SINCE):]
        return {"weighted": 100 * np.expm1(weight @ y), "recent": rate(last), "net": net(c, share), "fall": fall(last), "worst": fall(c), "vol": 100 * v, "ratio": weight @ y / v, "over": score(y - base)[0], "t": score(y - base)[1], "mix": 100 * m, "gap": score(d)[0], "gap_t": score(d)[1], "before": 100 * d[~new].mean(), "after": 100 * d[new].mean()}
    rows = {k: row(c) for k, c in C.items()}
    for k, g in T.items(): w = np.cumprod(g); rows[k] |= {"true": 100 * (w[-1] ** (252 / len(w)) - 1), "true_fall": 100 * (w / np.maximum.accumulate(w) - 1).min()}
    F = pd.DataFrame(rows).T; F.index.names = list(PARTS); F = F.sort_values("ratio", ascending=False); I = row(index, 0)
    pd.set_option("display.width", 250, "display.max_rows", 100, "display.float_format", "{:.1f}".format); F["ratio"] *= 10; print(t[0].date(), t[-1].date(), "index", {k: round(v, 1) for k, v in I.items()}); print(F.to_string()); F["ratio"] /= 10
    print("\nwhat one part changes, all else equal (average over the pairs, and in how many pairs the ratio is better)")
    for j, (name, values) in enumerate(PARTS.items()):
        for v in values[1:]:
            pairs = [(k, tuple(v if i == j else z for i, z in enumerate(k))) for k in rows if k[j] == values[0]]
            d = pd.DataFrame([{q: rows[b][q] - rows[a][q] for q in ("weighted", "recent", "net", "fall", "worst", "vol", "ratio", "gap", "before", "after")} for a, b in pairs]); print(f"{name:7} {values[0]} -> {v:7}", d.mean().round(2).to_dict(), f"{(d['ratio'] > 0).sum()} of {len(d)}")
    early, late = (pd.Series({k: (yearly(c)[m].mean() / (np.log(c)[(t.year >= SINCE) == z].std().mean() * 252 ** 0.5)) for k, c in C.items()}) for m, z in ((~new, False), (new, True)))
    print("rank correlation of return per risk, until 2016 with since 2017:", round(early.corr(late, method="spearman"), 2), "| the best ten until 2016 are on average number", round(late.rank(ascending=False)[early.nlargest(10).index].mean()), "of 72 after")
    safe = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 2)
    out = {"index": {k: safe(v) for k, v in I.items()}, "rows": [dict(zip(PARTS, k)) | {"live": LIVE.get(k)} | {q: safe(F.loc[k, q]) for q in F.columns} for k in F.index]}
    (Path(__file__).resolve().parents[1] / "state/league/combinations.json").write_text(json.dumps(out, separators=(",", ":")))
