"""Protocol 34, after the results: a share of the money in last year's three winners and the rest in the index, over the whole of 1996-2026.

    python winners_risk_whole.py DATA_A DATA_B [own]      lists until 1.2018 from A (only stocks that still trade), later ones from B
"""
import sys

import numpy as np

import winners_risk as R

TAX, FEE = 0.25, 0.0
a, b = R.load(sys.argv[1], "1996-01-01", "2018-01-31"), R.load(sys.argv[2], "2018-02-01", "2026-12-31")
VERSIONS = {1: {"size": 1}, 0.5: {"size": 0.5}, 0.25: {"size": 0.25}, 0.1: {"size": 0.1}}
if len(sys.argv) > 3:                                                              # protocol 35: sold below an average inside the year, and bought back
    VERSIONS = {"held all year": {}, "own average, every day": {"own": True, "every": "day"}, "own, every day, 3% room": {"own": True, "every": "day", "room": 0.03}, "own, every week": {"own": True, "every": "week"},
                "own, every month": {"own": True}, "the index's, every month": {"own": True, "market": True}}
parts, count = [], {}
for d in (a, b):
    L, g = R.Lines(d, 12), {}
    for k in (1, 3):
        g[k] = {}
        for z, kw in VERSIONS.items():
            g[k][z] = R.play(d, R.first(d, k), **kw)[0]; count.setdefault((k, z), []).append(R.orders[0] * len(d.at))
    parts.append((g, L.index, [str(x.date()) for x in d.at]))
at = parts[0][2] + parts[1][2]; gap = [(x, y) for x, y in zip(at[:-1], at[1:]) if (np.datetime64(y) - np.datetime64(x)).astype(int) > 45]
print(len(at), at[0], at[-1], "gaps:", gap)
index = np.concatenate([p[1] for p in parts])


def after_tax(stock, core, share):
    """Yearly growth of both parts. The stocks are sold every year, the index only to go back to the shares, and everything at the end."""
    s, c, basis, loss = share, 1 - share, 1 - share, 0.0
    for x, y in zip(stock, core):
        gain = s * (x - 1); s, c = s * x, c * y; total = s + c; want = total * (1 - share)
        if c > want: gain += (c - want) * (1 - basis / c); basis *= want / c
        else: basis += want - c
        use = min(max(gain, 0), loss); loss = loss - use if gain > 0 else loss - gain
        tax = TAX * max(gain - use, 0); s, c = total - want, want; s, c, basis = s * (1 - tax / total), c * (1 - tax / total), basis * (1 - tax / total)
    gain = c - basis
    return s + c - TAX * max(gain - loss, 0)


for k in (3, 1):
    g = {z: np.concatenate([p[0][k][z] for p in parts]) for z in VERSIONS}
    for z, x in {**g, 0: index}.items():
        rows = []
        for s in range(12):
            line = np.concatenate([x[j] for j in range(s, len(x), 12)]); n = len(line) / 252; w = np.cumprod(line)
            yearly, core = np.array([(g[1] if 1 in g else x)[j].prod() for j in range(s, len(x), 12)]), np.array([index[j].prod() for j in range(s, len(x), 12)])
            net = after_tax(yearly, core, z if 1 in g or z == 0 else 1)
            ref = np.concatenate([index[j] for j in range(s, len(x), 12)]).prod()
            rows.append((n, 100 * (w[-1] ** (1 / n) - 1), 100 * (net ** (1 / n) - 1), 100 * ((w / np.maximum.accumulate(w)).min() - 1), w[-1], net, w[-1] > ref, net > after_tax(yearly, core, 0)))
        r = np.array(rows, float); m = np.median(r, 0)
        print(f"{k} {z if isinstance(z, str) else f"stocks, {100 * z:3.0f}% of the money":26}: {m[1]:5.1f}% a year (from {r[:, 1].min():.1f} to {r[:, 1].max():.1f}), after tax {m[2]:5.1f}% | deepest fall {m[3]:4.0f}% (worst {r[:, 3].min():.0f}) | 50,000 became {5e4 * m[4]:,.0f}, after tax {5e4 * m[5]:,.0f} | ahead of the index in {r[:, 6].sum():.0f} of 12, after tax {r[:, 7].sum():.0f} | {m[0]:.1f} years | orders inside a year {sum(count.get((k, z), [0])) / len(index):.1f}")
