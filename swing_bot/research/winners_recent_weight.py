"""Protocol 38: every rule for last year's winners again, with 70% of the weight on the last ten years.

    python winners_recent_weight.py DATA_A DATA_B
"""
import sys

import numpy as np
import pandas as pd

import winners_risk as R
import winners_risk_papers as P

RECENT, SINCE, K = 0.7, 2017, 3


def every(d):
    own = lambda k=K, **kw: R.play(d, R.first(d, k), own=True, **kw)[0]; held = lambda k=K, **kw: R.play(d, R.first(d, k), **kw)[0]
    bot, bonds, gold, target = own(), P.growth(d, P.BOND), P.growth(d, P.GOLD), own(target=0.4); index = R.Lines(d, 12).index
    out = {"held all year": held(), "out below own average, every week": own(every="week"), "every day": own(every="day"), "the index's average": own(market=True), "stop 30%": held(stop=0.3), "trailing 25%": held(trail=0.25), "trailing 35%": held(trail=0.35),
           "one stock, in and out": own(1), "five stocks, in and out": own(5), "ten stocks, in and out": own(10)} | {("three, in and out" if k == "the bot" else k): v for k, v in P.variants(d).items()}
    return out | {"half bot, half index": P.blend([(0.5, bot), (0.5, index)]), "half target, quarter bonds, quarter gold": P.blend([(0.5, target), (0.25, bonds), (0.25, gold)]), "half index, quarter bonds, quarter gold": P.blend([(0.5, index), (0.25, bonds), (0.25, gold)]), "index": index}


if __name__ == "__main__":
    parts = [R.load(sys.argv[1], "1996-01-01", "2018-01-31"), R.load(sys.argv[2], "2018-02-01", "2026-12-31", unfinished=True)]; W = P.Whole(parts)
    got = [every(d) for d in parts]; C = {k: W.calendar(np.concatenate([g[k] for g in got])).loc["1997":] for k in got[0]}
    C["four starts, in and out"] = pd.DataFrame({s: P.split(C["three, in and out"], [s, s + 3, s + 6, s + 9]) for s in range(3)})
    mix = {m: W.calendar(np.concatenate([R.play(d, R.first(d, K), own=True, size=m)[0] for d in parts])).loc["1997":] for m in np.arange(0, 1.01, 0.05)}
    t = C["index"].index; years = np.arange(t[0].year, t[-1].year + 1); new = years >= SINCE; weight = np.where(new, RECENT / new.sum(), (1 - RECENT) / (~new).sum()); effective = 1 / (weight ** 2).sum()
    print(f"{t[0].date()} to {t[-1].date()}, {len(years)} years, like {effective:.0f} equal ones")
    yearly = lambda c: np.log(c).groupby(t.year).sum().mean(axis=1).to_numpy()
    vol = lambda c: (weight @ (np.log(c) ** 2).groupby(t.year).mean().mean(axis=1).to_numpy() * 252) ** 0.5
    fall = lambda c: 100 * np.median([((w := x.cumprod()) / w.cummax() - 1).min() for _, x in c.items()])
    rate = lambda c: 100 * (np.median([x.prod() ** (252 / len(x)) for _, x in c.items()]) - 1)
    score = lambda d: ((m := weight @ d), m / (weight @ (d - m) ** 2 / (effective - 1)) ** 0.5 if np.abs(d).max() > 1e-9 else 0.0)
    levels, ys, rows = {m: vol(c) for m, c in mix.items()}, {m: yearly(c) for m, c in mix.items()}, []; base = yearly(C["index"]); ahead = C["index"]
    def net(c, share):                                                              # the last ten years after tax, sold at every turn of the year
        x, i = (q.loc[str(SINCE):].groupby(q.loc[str(SINCE):].index.year).prod() for q in (c, C["index"])); return 100 * (np.median([P.after_tax(x[s].to_numpy(), i.iloc[:, 0].to_numpy(), share) for s in x]) ** (1 / len(x)) - 1)
    for k, c in C.items():
        y, v = yearly(c), vol(c); m = min(levels, key=lambda q: abs(levels[q] - v)); a, b = score(y - base), score(y - ys[m]); last = c.loc[str(SINCE):]; wins = np.mean([x.prod() > ahead.loc[str(SINCE):].iloc[:, 0].prod() for _, x in last.items()])
        rows.append((k, 100 * np.expm1(weight @ y), rate(last), fall(last), fall(c), 100 * v, 100 * a[0], a[1], 100 * m, 100 * b[0], b[1], wins, net(c, 0 if k == "index" else 1)))
    for r in sorted(rows, key=lambda r: -r[1]):
        print("{:42} weighted {:5.1f}% | 2017-2026 {:5.1f}%, fall {:4.0f} | deepest ever {:4.0f} | vol {:3.0f} | over the index {:+5.1f}, t {:+.1f} | over a mix of {:3.0f}% {:+5.1f}, t {:+.1f} | ahead since 2017 {:.0%} | 2017-2026 after tax {:.1f}%".format(*r))
