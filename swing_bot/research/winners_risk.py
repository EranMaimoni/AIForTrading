"""Protocol 34, step 2: ways to hold last year's winners with less risk, each against a plain mix with the index at the same volatility.

    python winners_risk.py DATA_A DATA_B DEAD abc     the files of winners_risk_data.py, and dead_ohlcv.parquet for the true lists
"""
import contextlib
import io
import sys

import numpy as np
import pandas as pd

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot.prices import fetch

COST, YEAR = 0.001, 252
spy = fetch("SPY", "1994-06-01", "2026-12-31"); SC = spy["close"] * spy["factor"]; SO = spy["open"] * spy["factor"]


class Set:
    """Cohorts bought at the open after `at` and held to the open after the next list. Arrays: cohort, session, stock."""

    def __init__(self, at, gain, c, o, dates, hold):
        self.at, self.gain, self.hold = pd.DatetimeIndex(at), gain, hold
        alive = np.isfinite(c)
        self.c = pd.DataFrame(c.transpose(1, 0, 2).reshape(c.shape[1], -1)).ffill().to_numpy().reshape(c.shape[1], c.shape[0], -1).transpose(1, 0, 2)
        self.o = np.where(np.isfinite(o) & alive, o, np.concatenate([self.c[:, :1], self.c[:, :-1]], 1))     # no trading: yesterday's price
        self.dates = dates                                                           # [cohort, 0..253]: the sessions from the decision on
        self.ic, self.io = SC.reindex(dates.ravel()).to_numpy().reshape(dates.shape), SO.reindex(dates.ravel()).to_numpy().reshape(dates.shape)
        r = np.diff(np.log(self.c), axis=1)
        self.r = np.concatenate([np.zeros_like(r[:, :1]), r], 1)
        self.vol = pd.DataFrame(self.r.transpose(1, 0, 2).reshape(r.shape[1] + 1, -1)).rolling(63, min_periods=21).std().to_numpy().reshape(r.shape[1] + 1, len(at), -1).transpose(1, 0, 2) * YEAR ** 0.5
        self.mean200 = pd.DataFrame(self.c.transpose(1, 0, 2).reshape(self.c.shape[1], -1)).rolling(200, min_periods=60).mean().to_numpy().reshape(self.c.shape[1], len(at), -1).transpose(1, 0, 2)
        self.jump = np.nanmax(self.r[:, 1:253], axis=1)
        self.always = np.ones(dates.shape, bool); self.week = np.zeros(dates.shape, bool); self.week[:, 1:-1] = np.diff(dates[:, 1:].astype("datetime64[D]").astype(int)) > 2
        self.up = (SC > SC.rolling(200).mean()).reindex(dates.ravel()).to_numpy().reshape(dates.shape)
        self.month = np.zeros(dates.shape, bool); self.month[:, 1:-1] = dates[:, 1:-1].astype("datetime64[M]") != dates[:, 2:].astype("datetime64[M]")


orders = [0.0]                                                                     # sales and purchases inside the year, per list, of the last play with `own`


def play(d: Set, pick, size=1.0, stop=0.0, trail=0.0, own=False, target=0.0, steps=1, half=False, inverse=False, every="month", room=0.0, market=False, both=False):
    """Daily growth of every cohort, [cohort, hold]: day 1 from the open of the purchase, the last day to the open of the sale."""
    n, k = pick.shape
    c, o, vol, mean = (np.take_along_axis(a[:, 252:], pick[:, None, :], 2) for a in (d.c, d.o, d.vol, d.mean200))
    share = np.full((n, k), 1 / k)
    if inverse:
        share = 1 / np.maximum(np.where(np.isfinite(vol[:, 0]), vol[:, 0], 0.5), 0.1); share /= share.sum(1, keepdims=True)
    full = share * size
    inside = full / steps if steps > 1 else full.copy()
    if target: inside = full * np.minimum(1, target / vol[:, 0])
    if target and own: inside = np.where(c[:, 0] > mean[:, 0], inside, 0)
    if market: mean = np.where(d.up[:, :, None], 0.0, np.inf) * np.ones((1, 1, k))      # the average of the index speaks for every stock
    if both: mean = np.where(d.up[:, :, None], mean, np.inf)
    if own and not target: inside = np.where(c[:, 0] > mean[:, 0], full, 0)
    want, out = inside.copy(), np.zeros((n, k), bool)
    stock, index = want * (1 - COST), 1 - want.sum(1)                              # worth, bought at the open of day 1
    entry, peak, halved, v = o[:, 1], o[:, 1].copy(), np.zeros((n, k), bool), np.ones(n)
    growth, held = np.ones((n, d.hold)), [want.sum(1)]; orders[0] = 0
    for t in range(1, d.hold + 1):
        if t > 1:                                                                  # the night, then the orders of yesterday's close
            stock, index = stock * o[:, t] / c[:, t - 1], index * d.io[:, t] / d.ic[:, t - 1]
            if change is not None:
                total = stock.sum(1) + index
                goal = np.where(mark, want * total[:, None], stock)
                index = index - (goal - stock).sum(1) - COST * np.abs(goal - stock).sum(1); stock = goal
        stock, index = stock * c[:, t] / o[:, t], index * d.ic[:, t] / d.io[:, t]
        if t == d.hold:                                                            # sold at the next open
            stock, index = stock * o[:, t + 1] / c[:, t] * (1 - COST), index * d.io[:, t + 1] / d.ic[:, t]
        total = stock.sum(1) + index; growth[:, t - 1] = total / v; v = total; held.append(stock.sum(1) / total)
        peak = np.maximum(peak, c[:, t]); change, mark = None, np.zeros((n, k), bool)
        fell = ~out & (((c[:, t] < (1 - stop) * entry) if stop else False) | ((c[:, t] < (1 - trail) * peak) if trail else False))
        if stop or trail:
            out |= fell; mark |= fell; want = np.where(out, 0, want); change = True
        if half:
            up = ~halved & (c[:, t] > 2 * entry); halved |= up
            want = np.where(up, (stock / total[:, None]) / 2, want); mark |= up; change = True
        if target or own or steps > 1:
            m = ({"month": d.month, "week": d.week, "day": d.always}[every])[:, t][:, None] & ~out
            if target and own: new = np.where(c[:, t] > mean[:, t], full * np.minimum(1, target / vol[:, t]), 0)
            elif target: new = full * np.minimum(1, target / vol[:, t])
            elif own:
                inside_now = stock > 0; above = np.where(inside_now, c[:, t] > mean[:, t] * (1 - room), c[:, t] > mean[:, t] * (1 + room))
                new = np.where(above, np.where(inside_now, stock / total[:, None], full), 0); m = m & (above != inside_now); orders[0] += (m.sum() / n)
            else: new = np.where((t < 21 * steps - 10), stock / total[:, None] + full / steps, stock / total[:, None])
            want = np.where(m, new, want); mark |= m; change = True
    return growth, np.mean(held)


def first(d, k): return np.tile(np.arange(k), (len(d.at), 1))
def choose(d, score, k): return np.argsort(-score, axis=1)[:, :k]


def rules(d, k):
    b = first(d, k); gone = np.where(d.jump >= np.log(1.2), -99.0, 0) - np.arange(d.gain.shape[1]) / 100
    out = {"as it is": play(d, b)}
    out |= {f"mix {int(100 * s)}%": play(d, b, size=s) for s in (0.75, 0.5, 0.25)}
    out |= {f"volatility target {int(100 * s)}%": play(d, b, target=s) for s in (0.25, 0.4)}
    out |= {f"stop {int(100 * s)}%": play(d, b, stop=s) for s in (0.2, 0.3, 0.4)}
    out |= {f"trailing {int(100 * s)}%": play(d, b, trail=s) for s in (0.25, 0.35, 0.5)}
    out |= {"own 200-day average": play(d, b, own=True), "in four parts": play(d, b, steps=4), "half after +100%": play(d, b, half=True),
            "calmest of ten": play(d, choose(d, -d.vol[:, 252], k)), "best per volatility": play(d, choose(d, np.log1p(np.maximum(d.gain, -0.9)) / d.vol[:, 252], k)), "without jumps of 20%": play(d, choose(d, gone, k))}
    if k > 1: out["inverse volatility"] = play(d, b, inverse=True)
    return out


class Lines:
    """The cohorts joined to lines of wealth: cohort j is followed by cohort j + step."""

    def __init__(self, d, step):
        self.d, self.step = d, step
        self.index = np.ones((len(d.at), d.hold)); i = d
        self.index[:, 0] = i.ic[:, 1] / i.io[:, 1]; self.index[:, 1:] = i.ic[:, 2:d.hold + 1] / i.ic[:, 1:d.hold]; self.index[:, -1] *= i.io[:, d.hold + 1] / i.ic[:, d.hold]

    def lines(self, g): return [np.concatenate([g[j] for j in range(s, len(g), self.step)]) for s in range(self.step)]

    def measure(self, g):
        r = [(x.prod() ** (YEAR / len(x)) - 1, np.log(x).std() * YEAR ** 0.5, (np.cumprod(x) / np.maximum.accumulate(np.r_[1, np.cumprod(x)])[1:]).min() - 1) for x in self.lines(g)]
        return 100 * np.median(np.array(r), 0)

    def yearly(self, g):
        s = pd.Series(np.log(g).ravel(), pd.DatetimeIndex(self.d.dates[:, 1:self.d.hold + 1].ravel())); years = s.groupby(s.index.year).agg(["sum", "count"])
        return (years["sum"] / years["count"] * YEAR)[years["count"] >= 100]


def same_risk(L, base, g, d, pick):
    """The plain mix with the index whose volatility equals that of `g`."""
    want, lo, hi = L.measure(g)[1], 0.0, 1.0
    if want >= L.measure(base)[1]: return base, 1.0
    for _ in range(7):
        mid = (lo + hi) / 2; m = play(d, pick, size=mid)[0]
        lo, hi = (mid, hi) if L.measure(m)[1] < want else (lo, mid)
    return m, mid


def report(title, d, step, sizes=(1, 3)):
    L = Lines(d, step); i = L.measure(L.index); table = {}
    print(f"\n{title}: {len(d.at)} lists, index {i[0]:.1f}% a year, volatility {i[1]:.0f}%, deepest fall {i[2]:.0f}%")
    for k in sizes:
        every = rules(d, k); base = every["as it is"][0]
        for name, (g, held) in every.items():
            a = L.measure(g); mix, share = same_risk(L, base, g, d, first(d, k)); b = L.measure(mix); y = L.yearly(g) - L.yearly(mix); t = y.mean() / y.std() * len(y) ** 0.5 if y.std() > 1e-6 else np.nan
            table[k, name] = (*a, a[0] - b[0], t)
            print(f"{k} {name:24}{a[0]:6.1f}% | volatility {a[1]:3.0f}% | deepest fall {a[2]:4.0f}% | in stocks {100 * held:3.0f}% | mix of the same volatility: {100 * share:3.0f}% in stocks, {b[0]:5.1f}%, fall {b[2]:4.0f}% | rule less mix {a[0] - b[0]:+5.1f}, t {t:+.1f}, better in {(y > 0).sum()} of {len(y)} years")
    return table


def load(path, lo, hi, hold=252, unfinished=0):
    """`unfinished`: also lists with so many sessions since, whose year is not over; after the last day nothing moves any more."""
    z = np.load(path, allow_pickle=True); days = pd.DatetimeIndex(z["days"]); at = pd.DatetimeIndex(z["at"])
    keep = [j for j, a in enumerate(at) if lo <= str(a.date()) <= hi and days.get_loc(a) + (unfinished or hold + 1) < len(days)]
    dates = np.array([days[days.get_loc(at[j]):][:254].values if days.get_loc(at[j]) + 254 <= len(days) else np.pad(days[days.get_loc(at[j]):].values, (0, 254 - len(days) + days.get_loc(at[j])), "edge") for j in keep])
    gain, c, o = z["gain"][keep], z["c"][keep].astype(float), z["o"][keep].astype(float)
    bad = np.nanmax(np.diff(np.log(c[:, :253]), axis=1), axis=1) > np.log(2.5)                 # a broken price and not a rise: such a stock goes to the end
    turn = np.argsort(bad, axis=1, kind="stable"); print("broken prices:", int(bad[:, :3].sum()))
    gain, c, o = np.take_along_axis(gain, turn, 1), np.take_along_axis(c, turn[:, None], 2), np.take_along_axis(o, turn[:, None], 2)
    jump = np.nanmax(np.abs(np.diff(np.log(c[:, 252:, :3]), axis=1))); print(f"largest move in a day while held: {100 * (np.exp(jump) - 1):.0f}%")
    d = Set(at[keep], gain, c, o, dates, hold); d.names = np.take_along_axis(z["names"][keep], turn, 1)
    return d


def true_lists(dead):
    """C: who really led the index at every turn of the year, protocol 30."""
    with contextlib.redirect_stdout(io.StringIO()):
        import last_year_winners_tax as W
        sys.argv = ["", dead]
        import last_year_winners_september as Z
    old = pd.read_parquet(dead); old.index = pd.DatetimeIndex(old["date"]); years = list(range(2012, 2026)); days = SC.index
    at, c, o, dates = [], np.full((14, 506, 5), np.nan), np.full((14, 506, 5), np.nan), []
    for j, y in enumerate(years):
        i = days.get_loc(days[days.year == y][-1]); w = days[i - 252:i + 254]; n = (days.year == y + 1).sum(); at.append(days[i])
        dates.append(np.pad(days[i:i + 254].values, (0, 254 - len(days[i:i + 254])), "edge"))
        for q, k in enumerate(W.TOP5[y]):
            b = W.B.get(k)
            if b is not None and (b.index.year == y + 1).sum() > 240:
                c[j, :len(w), q], o[j, :len(w), q] = (b["close"] * b["factor"]).reindex(w), (b["open"] * b["factor"]).reindex(w)
            elif (old["sym"] == k).any() and ((old["sym"] == k) & (old.index.year == y + 1)).sum() > 240:
                x = old[old["sym"] == k]; c[j, :len(w), q], o[j, :len(w), q] = x["c"].reindex(w), x["o"].reindex(w)
            else:                                                                  # only month ends are known: a smooth line between them, so its risk looks too small
                m = np.r_[1, np.cumprod(1 + Z.months(y, k))]; f = np.exp(np.interp(np.arange(n + 1), np.linspace(0, n, 13), np.log(m)))
                c[j, 252:252 + n + 1, q] = f; c[j, :252, q] = 1.0; c[j, 252 + n + 1:, q] = f[-1]; o[j, 1:, q] = c[j, :-1, q]; print("month ends only:", y + 1, k)
    d = Set(at, np.nan_to_num(np.exp(np.nansum(np.diff(np.log(c[:, :253]), axis=1), 1)) - 1), c, o, np.array(dates), 250); d.names = np.array([W.TOP5[y] for y in years])
    return d


def last(title, d, step):
    """The one combination that was registered, and how much money to put in."""
    L = Lines(d, step); i = L.measure(L.index); print(f"\n{title}: index {i[0]:.1f}%, fall {i[2]:.0f}%")
    for k in (1, 3):
        b = first(d, k); base = play(d, b)[0]
        for name, g in {"calmest of ten + trailing 25%": play(d, choose(d, -d.vol[:, 252], k), trail=0.25)[0], "inverse volatility": play(d, b, inverse=True)[0]}.items():
            a = L.measure(g); m, share = same_risk(L, base, g, d, b); q = L.measure(m); y = L.yearly(g) - L.yearly(m)
            print(f"  {k} {name}: {a[0]:.1f}%, volatility {a[1]:.0f}%, fall {a[2]:.0f}% | mix {100 * share:.0f}%: {q[0]:.1f}%, fall {q[2]:.0f}% | t {y.mean() / y.std() * len(y) ** 0.5:+.1f}")
        for name, kw in (("as it is", {}), ("own 200-day average", {"own": True})):
            print(f"  {k} {name}, by the share in stocks: " + " | ".join(f"{int(100 * z)}%: {a[0]:.1f}%, fall {a[2]:.0f}%" for z in (1, 0.5, 0.25, 0.1, 0.05) for a in [L.measure(play(d, b, size=z, **kw)[0])]))


def more(title, d, d3):
    """Rules 9 and 11, and how much the month of the start matters."""
    L, b1, b3 = Lines(d, 12), play(d, first(d, 1))[0], play(d, first(d, 3))[0]
    print(f"\n{title}")
    for k, b in ((1, b1), (3, b3)):
        r = np.array([100 * (x.prod() ** (YEAR / len(x)) - 1) for x in L.lines(b)]); i = np.array([100 * (x.prod() ** (YEAR / len(x)) - 1) for x in L.lines(L.index)]); m = [int(d.at[s].month) for s in range(12)]
        print(f"{k}, by the month of the list: " + "  ".join(f"{a}: {x:+.0f}%" for a, x in sorted(zip(m, r))) + f" | ahead of the index in {(r > i).sum()} of 12")
    for k in (5, 10):
        g = play(d, first(d, k))[0]; a = L.measure(g); mix, share = same_risk(L, b3, g, d, first(d, 3)); b = L.measure(mix); y = L.yearly(g) - L.yearly(mix)
        print(f"{k} stocks: {a[0]:.1f}%, volatility {a[1]:.0f}%, fall {a[2]:.0f}% | three mixed to the same volatility ({100 * share:.0f}%): {b[0]:.1f}%, fall {b[2]:.0f}% | t {y.mean() / y.std() * len(y) ** 0.5:+.1f}")
    Q = Lines(d3, 3)
    for k, b in ((1, b1), (3, b3)):
        g = play(d3, first(d3, k))[0]; a = Q.measure(g); lo, hi = 0.0, 1.0
        for _ in range(7):
            mid = (lo + hi) / 2; m = play(d, first(d, k), size=mid)[0]; lo, hi = (mid, hi) if L.measure(m)[1] < a[1] else (lo, mid)
        b = L.measure(m); y = (Q.yearly(g) - L.yearly(m)).dropna()
        print(f"{k}, a new list every quarter: {a[0]:.1f}%, volatility {a[1]:.0f}%, fall {a[2]:.0f}% | once a year, same volatility ({100 * mid:.0f}%): {b[0]:.1f}%, fall {b[2]:.0f}% | t {y.mean() / y.std() * len(y) ** 0.5:+.1f}")


if __name__ == "__main__":
    for which in sys.argv[4]:
        if which == "a": report("A, 1996-2016, stocks that still trade today", load(sys.argv[1], "1996-01-01", "2017-01-31"), 12)
        if which == "c": report("C, the true lists of 2013-2026, once a year", true_lists(sys.argv[3]), 1)
        if which == "x": last("A", load(sys.argv[1], "1996-01-01", "2017-01-31"), 12)
        if which == "y": last("B", load(sys.argv[2], "2016-12-01", "2026-12-31"), 12)
        if which == "z": last("C", true_lists(sys.argv[3]), 1)
        if which == "m": more("A, the other rules", load(sys.argv[1], "1996-01-01", "2017-01-31"), load(sys.argv[1], "1996-01-01", "2017-10-31", 63))
        if which == "n": more("B, the other rules", load(sys.argv[2], "2016-12-01", "2026-12-31"), load(sys.argv[2], "2016-12-01", "2026-12-31", 63))
        if which == "b": report("B, 2017-2026, with deleted stocks", load(sys.argv[2], "2016-12-01", "2026-12-31"), 12)
