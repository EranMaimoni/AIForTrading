"""Protocol 42: bots that learn from the ten bots of the three winners, each January from the 36 months before it.

    python winners_learning.py DATA_A DATA_B DEAD PATHS     PATHS: a csv to write, for winners_past.py
Writes state/league/learning.json: the months of 2024-2026 of every bot, where the live bots begin to learn.
"""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

import winners_combinations as X
from bot import learners as B

ARGS = list(sys.argv)                     # winners_risk changes sys.argv
src = open(X.__file__).read()
exec(textwrap.dedent(src[src.index("    parts = [R.load"):src.index("    index = W.calendar")]), X.__dict__)  # the same seventy-two, built by the same lines
W, C, P = X.W, X.C, X.P
NAME = B.POOL; assert NAME == {v: k for k, v in X.LIVE.items()}
index = W.calendar(W.index).loc["1997":]; t = index.index; YEARS = range(2000, 2027)
path = lambda k, s: index.iloc[:, 0] if k == "index" else C[NAME.get(k, k)].iloc[:, s % C[NAME.get(k, k)].shape[1]]
DAYS = {k: [path(k, s) for s in range(12)] for k in [*B.POOL, "index"]}
MONTHS = {k: [np.log(x).groupby(t.to_period("M")).sum() for x in v] for k, v in DAYS.items()}


ALIKE = {k: [sum(v) / 12] * 12 for k, v in MONTHS.items()}               # every method by its mean over the twelve starting months: less luck


def learner(rule, s, score="growth", every=1, back=3, by=MONTHS):
    """Growth a day from 2000, and the methods of every year."""
    out, chosen, old = [], [], {}
    for y in YEARS:
        if not old or (y - 2000) % every == 0:
            past = {k: v[s].loc[f"{max(1997, y - back)}-01":f"{y - 1}-12"] for k, v in by.items()}
            new = B.choose(rule, {k: float(v.mean() if score == "growth" else v.mean() / v.std()) for k, v in past.items()})
        moved = 0.5 * sum(abs(new.get(k, 0) - old.get(k, 0)) for k in {*new, *old}) if old else 0
        w = sum(share * path(k, s).loc[str(y)].cumprod() for k, share in new.items()); g = w / w.shift().fillna(1); g.iloc[0] *= 1 - 0.001 * moved
        out.append(g); chosen.append(new); old = new
    return pd.concat(out), chosen


if __name__ == "__main__":
    weight = np.array([0.7 / 10 if y >= 2017 else 0.3 / 17 for y in YEARS]); eff = 1 / (weight ** 2).sum(); i = index.loc["2000":].iloc[:, 0]; iy = i.groupby(i.index.year).prod().to_numpy()
    yearly = lambda c: np.log(c).groupby(c.index.year).sum().mean(axis=1).to_numpy()
    def score(d): m = weight @ d; return 100 * m, m / (weight @ (d - m) ** 2 / (eff - 1)) ** 0.5
    def cut(c, a, b, share=1):
        x = c.loc[a:b]; y, w = x.groupby(x.index.year).prod(), x.cumprod(); z = iy[[int(q) - 2000 for q in y.index]]
        return 100 * (np.median([P.after_tax(y[s].to_numpy(), z, share) for s in y]) ** (1 / len(y)) - 1), 100 * np.median((w / w.cummax() - 1).min())
    runs = {"index": (pd.DataFrame({0: i}), 0), "no learning": (pd.DataFrame({s: learner("all", s)[0] for s in range(12)}), 0)}; who = {}
    for rule in ("best", "three", "parts", "worst"):
        for how, kw in (("", {}), (", per risk", {"score": "ratio"}), (", every 3 years", {"every": 3}), (", 12 starts", {"by": ALIKE}), (", 5 years", {"back": 5})):
            got = [learner(rule, s, **kw) for s in range(12)]; runs[rule + how] = pd.DataFrame({s: g for s, (g, _) in enumerate(got)}), np.mean([sum(a != b for a, b in zip(q, q[1:])) for _, q in got]); who[rule + how] = [q for _, q in got]
    for k in B.POOL: runs["bot " + k] = pd.DataFrame({s: path(k, s).loc["2000":] for s in range(12)}), 0
    base, ix, rows = yearly(runs["no learning"][0]), yearly(runs["index"][0]), {}
    for k, (c, n) in runs.items():
        y = yearly(c); a, b = score(y - base), score(y - ix); share = 0 if k == "index" else 1
        rows[k] = {"weighted": 100 * np.expm1(weight @ y), "over_mix": a[0], "t": a[1], "over_index": b[0], "t_ix": b[1], "changes": n} | {q + z: v for q, (f, l) in {"all": ("2000", "2026"), "00-08": ("2000", "2008"), "09-16": ("2009", "2016"), "17-26": ("2017", "2026")}.items() for z, v in zip(("", "_fall"), cut(c, f, l, share))}
    pd.set_option("display.width", 250); print("after tax a year, and the deepest fall\n", pd.DataFrame(rows).T.round(1).to_string())
    for rule in ("best", "three"): print(rule, pd.Series([m for q in who[rule] for year in q for m in year]).value_counts(normalize=True).round(2).to_dict())
    print("parts, January lists", dict(zip(YEARS, ["+".join(map(str, next(iter(q)))) for q in who["parts"][0]])))
    s = [pd.Timestamp(d).month for d in W.dates[:12, 1]].index(1); print("January column", s)
    months = {k: {str(m): round(float(v), 5) for m, v in MONTHS[k][s].loc["2024-01":"2026-12"].items()} for k in MONTHS}; print({k: round(100 * np.expm1(sum(v.values()) / 3), 1) for k, v in months.items()})
    for rule in ("best", "three", "parts"): print("January 2027:", rule, B.choose(rule, {k: sum(v.values()) / 36 for k, v in months.items()}))
    pd.DataFrame({k: learner(v, s)[0] for k, v in B.RULES.items()}).to_csv(ARGS[4])
    (Path(__file__).resolve().parents[1] / "state/league/learning.json").write_text(json.dumps(months, separators=(",", ":")))
