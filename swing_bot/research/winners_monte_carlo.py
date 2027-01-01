"""Protocol 36: 20,000 possible futures of the bot top3_own, drawn in blocks of three years in a row.

    python winners_monte_carlo.py DATA_A DATA_B DEAD
"""
import sys

import numpy as np

import winners_risk as R

N, BLOCK, YEARS, TAX, START = 20000, 3, 10, 0.25, 50000.0


def futures(stock, index, step, seed):
    """Rows of cohorts: every future is ten years, in blocks of three that followed each other."""
    r, n = np.random.default_rng(seed), len(index)
    first = r.integers(0, n, (N, -(-YEARS // BLOCK)))
    return ((first[:, :, None] + step * np.arange(BLOCK)) % n).reshape(N, -1)[:, :YEARS]


def net_bot(y):
    """Worth after tax at the end of every year: sold every year, losses are carried on."""
    v, loss, out = np.ones(len(y)), np.zeros(len(y)), []
    for k in range(y.shape[1]):
        gain = v * (y[:, k] - 1) - loss; v = v * y[:, k] - TAX * np.maximum(gain, 0); loss = np.maximum(-gain, 0); out.append(v)
    return np.array(out).T


def falls(daily, pick, years):
    """Deepest fall from a peak inside the first `years`, daily prices."""
    out = np.empty(len(pick))
    for a in range(0, len(pick), 2000):
        w = np.cumsum(daily[pick[a:a + 2000, :years]].reshape(len(pick[a:a + 2000]), -1), 1); out[a:a + 2000] = (w - np.maximum.accumulate(np.maximum(w, 0), 1)).min(1)
    return np.exp(out) - 1


def show(title, parts, step):
    own = np.concatenate([R.play(d, R.first(d, 3), own=True)[0] for d in parts]); held = np.concatenate([R.play(d, R.first(d, 3))[0] for d in parts]); index = np.concatenate([R.Lines(d, step).index for d in parts])
    pick = futures(own, index, step, 36); i = np.cumprod(index.prod(1)[pick], 1); net_i = i - TAX * np.maximum(i - 1, 0)
    print(f"\n{title}: {len(index)} lists")
    for name, g in (("in and out", own), ("held", held), ("index", index)):
        net = net_i if name == "index" else net_bot(g.prod(1)[pick])
        for y in (1, 3, 5, 10):
            v = net[:, y - 1]; f = falls(np.log(g).astype(np.float32), pick, y); q = np.percentile(v, [5, 25, 50, 75, 95]) * START
            print(f"{name:11}{y:3} years | 5% {q[0]:>9,.0f} | 25% {q[1]:>9,.0f} | middle {q[2]:>9,.0f} ({100 * (np.median(v) ** (1 / y) - 1):+.1f}% a year) | 75% {q[3]:>10,.0f} | 95% {q[4]:>11,.0f} | ahead of the index {100 * (v > net_i[:, y - 1]).mean():3.0f}% | lost money {100 * (v < 1).mean():3.0f}% | lost half {100 * (v < 0.5).mean():3.0f}% | fall of 50% on the way {100 * (f < -0.5).mean():3.0f}%, of 30% {100 * (f < -0.3).mean():3.0f}%, middle fall {100 * np.median(f):.0f}%")


if __name__ == "__main__":
    a, b = R.load(sys.argv[1], "1996-01-01", "2018-01-31"), R.load(sys.argv[2], "2018-02-01", "2026-12-31")
    show("1996-2026", [a, b], 12); show("2018-2026", [b], 12); show("true lists 2013-2026", [R.true_lists(sys.argv[3])], 1)
