"""Protocol 37: what the literature offers to lower the risk of the bot top3_own, each against the bot mixed with the index at the same volatility.

    python winners_risk_papers.py DATA_A DATA_B DEAD
"""
import copy
import sys

import numpy as np
import pandas as pd

import winners_risk as R
from bot.prices import fetch

src = open(__file__.replace("risk_papers", "risk_whole")).read(); a_ = src.index("def after_tax"); TAX = 0.25; exec(src[a_:src.index("\n\n\n", a_)])
K, DAYS = 3, R.SC.index
bond = fetch("VFITX", "1994-06-01", "2026-12-31"); BOND = (bond["close"] * bond["factor"]).reindex(DAYS).ffill()
g = fetch("GC=F", "2000-08-25", "2026-12-31")["close"].reindex(DAYS).ffill(); GOLD = g.pct_change().where(g.shift().notna(), BOND.pct_change()).fillna(0).add(1).cumprod()
late = lambda c: c.shift().fillna(c.iloc[0])                                         # only closes are known: the night counts as nothing


def guarded():
    """The index while it ended the last month above its 200-day average, and bonds otherwise; switched at the open."""
    up = (R.SC > R.SC.rolling(200).mean()); last = pd.Series(DAYS.to_period("M"), DAYS) != pd.Series(DAYS.to_period("M"), DAYS).shift(-1)
    state = up.where(last).ffill().fillna(True).astype(bool); now, before = state.shift().fillna(True).astype(bool), state.shift(2).fillna(True).astype(bool)
    night = np.where(before, R.SO / R.SC.shift(), 1.0); day = np.where(now, R.SC / R.SO, BOND / BOND.shift()); night[0] = day[0] = 1
    close = pd.Series(np.cumprod(night * day), DAYS); return close, close / day


def parked(d, close, open_):
    e = copy.copy(d); e.ic, e.io = close.reindex(d.dates.ravel()).to_numpy().reshape(d.dates.shape), open_.reindex(d.dates.ravel()).to_numpy().reshape(d.dates.shape); return e


def growth(d, close):
    v = close.reindex(d.dates.ravel()).to_numpy().reshape(d.dates.shape); return v[:, 1:d.hold + 1] / v[:, :d.hold]


def blend(parts):
    w = sum(s * np.cumprod(x, 1) for s, x in parts); return w / np.concatenate([np.ones((len(w), 1)), w[:, :-1]], 1)


def scores(d):
    r = d.r[:, 1:253]; n = r.shape[2]
    m = np.array([np.diff(np.log(R.SC.iloc[DAYS.get_loc(x) - 252:DAYS.get_loc(x) + 1].to_numpy())) for x in d.at]); mc = m - m.mean(1, keepdims=True); rc = r - r.mean(1, keepdims=True)
    beta = (rc * mc[:, :, None]).sum(1) / (mc ** 2).sum(1)[:, None]; rest = r - beta[:, None, :] * m[:, :, None]
    z = rc / np.sqrt((rc ** 2).sum(1, keepdims=True)).clip(1e-9); corr = np.einsum("tik,ti->tk", z, z[:, :, 0]); corr[:, 0] = -9
    bad = np.where((r == 0).mean(1) > 0.3, -9.0, 0)
    return {"smooth rise": ((r > 0).mean(1) - (r < 0).mean(1)) + bad, "the stock's own rise": rest.mean(1) / rest.std(1).clip(1e-4) + bad, "no acceleration": -r[:, 126:].sum(1) / r.sum(1).clip(0.05) + bad, "different from the first": -corr + bad}


def variants(d):
    b, (gc, go) = R.first(d, K), GUARD; f = lambda e, pick=b, **kw: R.play(e, pick, own=True, **kw)[0]; base = f(d); bonds, gold = growth(d, BOND), growth(d, GOLD)
    out = {"the bot": base, "out money in bonds": f(parked(d, BOND, late(BOND))), "out money in the index or bonds": f(parked(d, gc, go)), "all in bonds in a falling market": f(parked(d, gc, go), both=True), "volatility target 40%": f(d, target=0.4)}
    out |= {n: f(d, R.choose(d, s, K)) for n, s in scores(d).items()}
    return out | {"half bonds": blend([(0.5, base), (0.5, bonds)]), "quarter bonds, quarter gold": blend([(0.5, base), (0.25, bonds), (0.25, gold)]), "bonds rule + half bonds and gold": blend([(0.5, f(parked(d, gc, go), both=True)), (0.25, bonds), (0.25, gold)])}


GUARD = guarded()


class Whole(R.Lines):
    """A and B joined, as lines that go on through both."""

    def __init__(self, parts):
        self.step, self.index = 12, np.concatenate([R.Lines(d, 12).index for d in parts]); self.dates = np.concatenate([d.dates for d in parts])

    def yearly(self, g):
        s = pd.Series(np.log(g).ravel(), pd.DatetimeIndex(self.dates[:, 1:253].ravel())); y = s.groupby(s.index.year).agg(["sum", "count"]); return (y["sum"] / y["count"] * 252)[y["count"] >= 100]

    def tax(self, g, share=1):
        return 100 * np.median([after_tax(x := np.array([g[j].prod() for j in range(s, len(g), 12)]), np.array([self.index[j].prod() for j in range(s, len(g), 12)]), share) ** (1 / len(x)) - 1 for s in range(12)])

    def calendar(self, g):
        """Daily growth of every line on the same calendar; a day between two lists is in the index."""
        t = DAYS[(DAYS > self.dates[11, 1]) & (DAYS <= self.dates[-12, 252])]; ix = (R.SC / R.SC.shift()).reindex(t); out = {}
        for s in range(12):
            x = pd.Series(np.concatenate([g[j] for j in range(s, len(g), 12)]), pd.DatetimeIndex(np.concatenate([self.dates[j, 1:253] for j in range(s, len(g), 12)]))); out[s] = x[~x.index.duplicated(keep="first")].reindex(t).fillna(ix)
        return pd.DataFrame(out)


def split(c, lines):
    """Money divided among several starting months, made equal again every January."""
    out = []
    for _, y in c[list(lines)].groupby(c.index.year):
        w = y.cumprod().mean(axis=1); out.append(w / w.shift().fillna(1))
    return pd.concat(out)


def stat(x): w = np.cumprod(x.to_numpy()); return 100 * (w[-1] ** (252 / len(w)) - 1), 100 * np.log(x).std() * 252 ** 0.5, 100 * (w / np.maximum.accumulate(w) - 1).min()


if __name__ == "__main__":
    a, b = R.load(sys.argv[1], "1996-01-01", "2018-01-31"), R.load(sys.argv[2], "2018-02-01", "2026-12-31")
    va, vb = variants(a), variants(b); LA, LB, W = R.Lines(a, 12), R.Lines(b, 12), Whole([a, b]); join = lambda f: np.concatenate([f(a), f(b)])
    mixes = {m: join(lambda d: R.play(d, R.first(d, K), own=True, size=m)[0]) for m in np.arange(0, 1.01, 0.05)}; n = len(a.at)
    def same(L, vol, part):
        return min(mixes, key=lambda m: abs(L.measure(part(mixes[m]))[1] - vol))
    print("index", W.measure(W.index).round(1), "after tax", round(W.tax(W.index, 0), 1))
    for name in va:
        x = np.concatenate([va[name], vb[name]]); m = W.measure(x); s = same(W, m[1], lambda z: z); q = W.measure(mixes[s]); y = W.yearly(x) - W.yearly(mixes[s]); t = y.mean() / y.std() * len(y) ** 0.5 if y.std() > 1e-9 else 0
        ma, mb = LA.measure(va[name]), LB.measure(vb[name]); sa, sb = same(LA, ma[1], lambda z: z[:n]), same(LB, mb[1], lambda z: z[n:])
        print(f"{name:34} 1996-2026 {m[0]:5.1f}% (tax {W.tax(x):4.1f}), vol {m[1]:3.0f}, fall {m[2]:4.0f} | mix {100 * s:3.0f}%: {q[0]:5.1f}%, fall {q[2]:4.0f} | gap {m[0] - q[0]:+5.1f}, t {t:+.1f}, {(y > 0).sum()}/{len(y)} || to 2018 {ma[0]:5.1f}%, fall {ma[2]:4.0f}, gap {ma[0] - LA.measure(mixes[sa][:n])[0]:+5.1f} || from 2018 {mb[0]:5.1f}%, fall {mb[2]:4.0f}, gap {mb[0] - LB.measure(mixes[sb][n:])[0]:+5.1f}")
    print("\nseveral starting months, the same calendar for all")
    cal = {m: W.calendar(z) for m, z in mixes.items() if round(100 * m) % 10 == 0}; cut = "2018-02-28"
    for name, sets in {"one start": [[s] for s in range(12)], "four starts": [[s, s + 3, s + 6, s + 9] for s in range(3)], "twelve starts": [range(12)]}.items():
        for label, c in (("the bot", cal[1.0]), ("all in bonds in a falling market", W.calendar(np.concatenate([va["all in bonds in a falling market"], vb["all in bonds in a falling market"]])))):
            x = [split(c, s) for s in sets]; out = []
            for lo, hi in (("1997", "2026-12-31"), ("1997", cut), (cut, "2026-12-31")):
                v = np.median([stat(z[lo:hi]) for z in x], 0); ms = {m: np.median([stat(k[s][lo:hi]) for s in range(12)], 0) for m, k in cal.items()}; best = min(ms, key=lambda m: abs(ms[m][1] - v[1]))
                yr = lambda z: np.log(z[lo:hi]).groupby(z[lo:hi].index.year).sum(); d = np.mean([yr(z) for z in x], 0) - np.mean([yr(cal[best][s]) for s in range(12)], 0)
                out.append(f"{v[0]:5.1f}%, vol {v[1]:3.0f}, fall {v[2]:4.0f}, mix {100 * best:3.0f}% {ms[best][0]:5.1f}% fall {ms[best][2]:4.0f}, t {d.mean() / d.std() * len(d) ** 0.5:+.1f}")
            print(f"{name:14} {label:33}", " || ".join(out))
