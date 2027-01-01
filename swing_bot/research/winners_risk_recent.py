"""Protocol 35, only the recent years, after the results: 2018-2026 from every month, and the true lists of 2013-2026.

    python winners_risk_recent.py DATA_B DEAD
"""
import sys

import numpy as np

import winners_risk as R

src = open(__file__.replace("recent", "whole")).read(); a = src.index("def after_tax"); TAX = 0.25; exec(src[a:src.index("\n\n\n", a)])
b, c = R.load(sys.argv[1], "2018-02-01", "2026-12-31"), R.true_lists(sys.argv[2])
VERSIONS = {"held": {}, "every day": {"own": True, "every": "day"}, "every week": {"own": True, "every": "week"}, "every month": {"own": True}, "the index's, every month": {"own": True, "market": True}}
for title, d, step in (("2018-2026, 12 starts", b, 12), ("true lists, 2013-2026", c, 1), ("true lists, 2020-2026", c, 1)):
    L = R.Lines(d, step); skip = 7 if "2020" in title else 0
    for k in (3, 1):
        for name, kw in {**VERSIONS, "index": None}.items():
            g = L.index if kw is None else R.play(d, R.first(d, k), **kw)[0]; rows = []
            for s in range(step):
                j = range(s + skip, len(g), step); line = np.concatenate([g[i] for i in j]); n = len(line) / 252; w = np.cumprod(line); y, core = np.array([g[i].prod() for i in j]), np.array([L.index[i].prod() for i in j])
                net, ref = after_tax(y, core, 0 if kw is None else 1), after_tax(core, core, 0)
                rows.append((100 * (w[-1] ** (1 / n) - 1), 100 * (net ** (1 / n) - 1), 100 * (w / np.maximum.accumulate(np.r_[1, w])[1:] - 1).min(), 5e4 * net, net > ref, n))
            m = np.median(np.array(rows, float), 0); print(f"{title} | {k} {name:25} {m[0]:5.1f}% a year, after tax {m[1]:5.1f}%, fall {m[2]:4.0f}%, 50,000 -> {m[3]:,.0f} | ahead of the index after tax in {sum(r[4] for r in rows)} of {len(rows)} | {m[5]:.1f} years")
