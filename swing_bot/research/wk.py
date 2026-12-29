"""Survivorship-free weekly test: only one bar per week (decision day close) for survivors and delisted names alike.
Overlapping cohorts: every week buy the whole pool in equal amounts, hold H weeks; the return series is the average of the live cohorts."""

import sys, time, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
from dec import *
import mkpx

IDX = pd.read_pickle("../data/index.pkl")


def weekly(with_dead=True, a="2018-05-01", b="2025-12-31"):
    z = np.load("../data/panel.npz", allow_pickle=True)
    dates = pd.DatetimeIndex(z["dates"])
    dec = decision_mask(dates)
    k = np.flatnonzero(dec & (dates >= "2017-05-01") & (dates <= b))
    wd = dates[k]
    S = list(z["syms"])
    C = z["c"][k].astype(float)
    raw = z["raw"][k].astype(float)
    dv = z["dv"][k].astype(float)
    hair = np.zeros(len(S))
    src = np.zeros(len(S), int)
    if with_dead:
        d, _ = mkpx.dead_rows(set(str(x.date()) for x in wd))
        d = mkpx.separate(d, dates, z["syms"], z["raw"], z["dv"])
        d, bad = mkpx.drop_dupes(d, dates, z["syms"], z["raw"], z["dv"])
        n = d.groupby("sym").size()
        d = d[d.sym.isin(n[n >= 5].index)]
        x = mkpx.adjust(d)
        h = mkpx.haircuts(x, dates[-1]).set_index("sym").hair
        names = sorted(x.sym.unique())
        ix = {s: j for j, s in enumerate(names)}
        ti = {d: j for j, d in enumerate(wd)}
        x = x[x.date.isin(ti)]
        r = x.date.map(ti).values
        c = x.sym.map(ix).values

        def M(col):
            m = np.full((len(wd), len(names)), np.nan)
            m[r, c] = x[col].values
            return m

        C = np.hstack([C, M("c")])
        raw = np.hstack([raw, M("raw")])
        dv = np.hstack([dv, M("dv")])
        S += names
        hair = np.r_[hair, [h[s] for s in names]]
        src = np.r_[src, np.ones(len(names), int)]
    return dict(dates=wd, syms=np.array(S, dtype=object), c=C, raw=raw, dv=dv, valid=np.isfinite(C), hair=hair, src=src)


def feats(W):
    f = lambda x: pd.DataFrame(x)
    C = f(W["c"])
    F = {}
    F["mdv"] = f(W["dv"]).rolling(4, min_periods=2).median().values
    ff = C.ffill(limit=2)
    F["mom"] = (ff.shift(4) / ff.shift(52) - 1).values
    F["s200"] = ff.rolling(40, min_periods=30).mean().values
    F["vol"] = np.log(ff / ff.shift(1)).rolling(13, min_periods=10).std().values * np.sqrt(52)
    F["age"] = (~ff.isna()).cumsum().values
    F["hi"] = (ff / ff.rolling(52, min_periods=40).max()).values
    F["U"] = W["valid"] & (W["raw"] >= 5) & (F["mdv"] >= 1e7) & (F["age"] >= 52)
    F["up"] = F["U"] & (W["c"] > F["s200"])
    F["mr"] = f(np.where(F["U"], F["mom"], np.nan)).rank(axis=1, pct=True).values
    F["va"] = F["mom"] / F["vol"]
    F["vr"] = f(np.where(F["U"], F["va"], np.nan)).rank(axis=1, pct=True).values
    F["dr"] = f(np.where(F["U"], F["mdv"], np.nan)).rank(axis=1, ascending=False).values
    big = F["U"] & (F["dr"] <= 500)
    F["big"] = big
    F["bmr"] = f(np.where(big, F["mom"], np.nan)).rank(axis=1, pct=True).values
    F["bvr"] = f(np.where(big, F["va"], np.nan)).rank(axis=1, pct=True).values
    F["cost"] = np.where(F["mdv"] >= 2e8, 0.0005, np.where(F["mdv"] >= 5e7, 0.001, np.where(F["mdv"] >= 2e7, 0.0015, 0.0025)))
    return F


def weekret(W):
    """return from week t-1 to t; a vanished stock earns -haircut once, then nothing"""
    C = pd.DataFrame(W["c"])
    ff = C.ffill().values
    R = ff[1:] / ff[:-1] - 1
    R = np.vstack([np.full(R.shape[1], np.nan), R])
    T = len(C)
    v = W["valid"]
    last = T - 1 - np.argmax(v[::-1], 0)
    for i in np.flatnonzero(W["hair"] > 0):
        if last[i] + 1 < T:
            R[last[i] + 1, i] = -W["hair"][i]
    return np.nan_to_num(np.clip(R, -1, 5))


def cohorts(R, E, cost, H, netcost=True):
    """E[t,i]: member of the pool at close t. returns weekly series aligned to R rows"""
    T = len(R)
    num = np.zeros(T)
    den = np.zeros(T)
    G = np.cumprod(1 + R, axis=0)
    for t in range(T - 1):
        i = np.flatnonzero(E[t])
        if len(i) < 5:
            continue
        e = min(T - 1, t + H)
        v = np.vstack([np.ones(len(i)), np.cumprod(1 + R[t + 1 : e + 1][:, i], 0)])
        p = v.mean(1)
        r = p[1:] / p[:-1] - 1
        c = cost[t, i].mean()
        if netcost:
            r[0] -= c
            r[-1] -= c
        num[t + 1 : e + 1] += r
        den[t + 1 : e + 1] += 1
    return np.where(den > 0, num / den, np.nan)


def nw(x, l=6):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, l + 1):
        s += 2 * (1 - k / (l + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n)


def spyweek(W):
    s = IDX["SPY"].adj.reindex(W["dates"])
    return s.pct_change().values


def pools(W, F, SB):
    u, up = F["U"], F["up"]
    return {
        "universe": u,
        "universe up": up,
        "SB any": u & SB,
        "SB up": up & SB,
        "mom10 up": up & (F["mr"] >= 0.9),
        "volmom10 up": up & (F["vr"] >= 0.9),
        "big500": F["big"],
        "big500 up": F["big"] & up,
        "big500 mom20 up": F["big"] & up & (F["bmr"] >= 0.8),
        "big500 volmom20 up": F["big"] & up & (F["bvr"] >= 0.8),
        "SB up mom50": up & SB & (F["mr"] >= 0.5),
        "SB big500": F["big"] & SB,
    }


def table(W, F, SB, H=12, per=(("2018-07-01", "2023-12-31"), ("2024-01-01", "2025-12-31"), ("2018-07-01", "2025-12-31")), names=None):
    R = weekret(W)
    D = W["dates"]
    m = spyweek(W)
    irx = (IDX["^IRX"].c.reindex(D).ffill().values / 100) / 52
    P = pools(W, F, SB)
    S = {k: cohorts(R, E, F["cost"], H) for k, E in P.items() if names is None or k in names}
    base = S["universe up"]
    out = []
    for k, s in S.items():
        row = {"pool": k, "n": int(P[k][(D >= "2018-07-01")].sum(1).mean())}
        for a, b in per:
            q = (D >= a) & (D <= b) & np.isfinite(s)
            x = s[q]
            y = m[q]
            rf = irx[q]
            yr = len(x) / 52
            tag = a[2:4] + "-" + b[2:4]
            e = np.cumprod(1 + x)
            beta = np.cov(x, y)[0, 1] / y.var(ddof=1)
            al = (x - rf) - beta * (y - rf)
            row |= {
                f"{tag} CAGR": 100 * (e[-1] ** (1 / yr) - 1),
                f"{tag} Sh": (x - rf).mean() / x.std() * 52**0.5,
                f"{tag} DD": 100 * (e / np.maximum.accumulate(e) - 1).min(),
                f"{tag} vsCtl": 100 * 52 * (x - base[q]).mean(),
                f"{tag} t": nw(x - base[q]) if k != "universe up" else np.nan,
                f"{tag} alpha": 100 * 52 * al.mean(),
                f"{tag} tA": nw(al),
            }
        out.append(row)
    r = {"pool": "SPY", "n": 1}
    for a, b in per:
        q = (D >= a) & (D <= b)
        x = m[q]
        rf = irx[q]
        e = np.cumprod(1 + x)
        tag = a[2:4] + "-" + b[2:4]
        r |= {
            f"{tag} CAGR": 100 * (e[-1] ** (52 / len(x)) - 1),
            f"{tag} Sh": (x - rf).mean() / x.std() * 52**0.5,
            f"{tag} DD": 100 * (e / np.maximum.accumulate(e) - 1).min(),
        }
    return pd.DataFrame(out + [r]).set_index("pool"), S


if __name__ == "__main__":
    t = time.time()
    dead = len(sys.argv) < 2 or sys.argv[1] != "surv"
    W = weekly(dead)
    F = feats(W)
    SB, used, mm = strong_buy(dict(syms=W["syms"], valid=W["valid"], dates=W["dates"]), np.ones(len(W["dates"]), bool))
    print("dead names", int(W["src"].sum()), "weeks", len(W["dates"]), "SB rows/missing", mm, "universe size", F["U"].sum(1)[60::60])
    for H in (4, 12):
        X, _ = table(W, F, SB, H)
        print(f"\nHold {H} weeks")
        print(X.round(2).to_string())
    print("secs", round(time.time() - t))
