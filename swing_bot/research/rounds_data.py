"""Data for the rounds of PROTOCOL.md: daily panel 1995-2026 and, for every weekly decision, the signals of the 1000 most traded stocks."""
import glob, os, time
import numba as nb
import numpy as np
import pandas as pd
from dec import decision_mask
from feats import wilder, truerange

SIGNALS = ["mom", "resmom", "high52", "rev5", "rev21", "calm", "nolottery", "news", "attention", "lowbeta"]
EXTRA = ["mdv20", "up", "atrp"]
TOP = 1000


def join(out="../data/panel95.npz"):
    """Put 1995-2009 in front of the existing 2010-2026 panel; the overlap in January 2010 fixes the scale of each stock."""
    z = np.load("../data/panel.npz", allow_pickle=True)
    syms, new = z["syms"], pd.DatetimeIndex(z["dates"])
    old = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("../data/old/b*.parquet"))], ignore_index=True)
    old = old[old[["o", "h", "l", "c", "adj"]].gt(0).all(axis=1)]
    cal = pd.read_pickle("../data/index_old.pkl")["SPY"].index
    cal = cal[cal < new[0]]
    dates = cal.append(new)
    col, row = pd.Series(np.arange(len(syms)), index=syms), pd.Series(np.arange(len(dates)), index=dates)
    old = old[old.date.isin(dates)]
    r, c = row.loc[old.date].values, col.loc[old.sym].values
    k = (old.adj / old.c).values
    X = {x: (old[x].values * k) for x in "ohlc"} | {"raw": (old.c * old.sf).values, "dv": (old.c * old.v).values}
    off, ov = len(cal), r >= len(cal)
    scale = {}
    for f in ("c", "raw"):
        q = pd.DataFrame({"c": c[ov], "x": z[f][r[ov] - off, c[ov]] / X[f][ov]}).groupby("c").x.agg(["median", "min", "max"])
        scale[f] = q["median"].reindex(np.arange(len(syms))).values
        print(f, "names with overlap", len(q), "scale within 1% of 1:", round(((q["median"] - 1).abs() < 0.01).mean(), 3), "unstable:", int(((q["max"] / q["min"]) > 1.02).sum()))
    P = {}
    for f in ("o", "h", "l", "c", "raw", "dv"):
        a = np.full((len(dates), len(syms)), np.nan, np.float32)
        a[off:] = z[f]
        s = scale["raw"] if f == "raw" else (np.ones(len(syms)) if f == "dv" else scale["c"])
        b = ~ov & np.isfinite(scale["c"][c]) & np.isfinite(scale["raw"][c])
        a[r[b], c[b]] = X[f][b] * s[c[b]]
        P[f] = a
    P["h"] = np.fmax(P["h"], np.fmax(P["o"], P["c"]))
    P["l"] = np.fmin(P["l"], np.fmin(P["o"], P["c"]))
    np.savez(out, valid=np.isfinite(P["o"]) & np.isfinite(P["c"]), dates=dates.values, syms=syms, **P)
    print("panel", P["c"].shape, "names per year", {int(y): int(np.isfinite(P["c"][dates.year == y]).any(0).sum()) for y in (1995, 2000, 2005, 2010, 2015, 2020, 2026)})


@nb.njit(parallel=True, cache=True)
def signal_rows(C, H, DV, V, M, rows, nf):
    """Every signal at the close of each decision session, from that stock's own bars up to that close. Higher = better by the story."""
    T, N = C.shape
    out = np.full((nf, len(rows), N), np.nan, np.float32)
    for i in nb.prange(N):
        idx = np.flatnonzero(V[:, i])
        n = len(idx)
        if n < 253:
            continue
        c, h, dv, m = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        for k in range(n):
            t = idx[k]
            c[k], h[k], dv[k], m[k] = C[t, i], H[t, i], DV[t, i], M[t]
        r, mr = np.zeros(n), np.zeros(n)
        r[1:], mr[1:] = c[1:] / c[:-1] - 1, m[1:] / m[:-1] - 1
        for w in range(len(rows)):
            t = rows[w]
            if not V[t, i]:
                continue
            k = np.searchsorted(idx, t)
            if k < 252:
                continue
            x, y = r[k - 251 : k + 1], mr[k - 251 : k + 1]
            beta = ((x - x.mean()) * (y - y.mean())).mean() / y.var()
            e = x[:-21] - beta * y[:-21]
            week, month, quarter = dv[k - 4 : k + 1].mean(), r[k - 20 : k + 1], dv[k - 62 : k + 1]
            j = k - 62 + np.argmax(quarter)
            v = np.array([
                c[k - 21] / c[k - 252] - 1,
                e.sum() / (e.std() * np.sqrt(len(e)) + 1e-9),
                c[k] / h[k - 251 : k + 1].max(),
                -(c[k] / c[k - 5] - 1),
                -(c[k] / c[k - 21] - 1),
                -r[k - 62 : k + 1].std(),
                -np.sort(month)[-5:].mean(),
                r[j] - mr[j],
                np.log((week + 1) / (quarter.mean() + 1)),
                -beta,
                np.median(dv[k - 19 : k + 1]),
                1.0 if c[k] > c[k - 199 : k + 1].mean() else 0.0,
                0.0,
            ])
            out[:, w, i] = v
    return out


def ranks(x):
    """cross-sectional percentile rank, centred on zero; missing values are neutral"""
    return (pd.DataFrame(x).rank(axis=1, pct=True) - 0.5).fillna(0).values.astype(np.float32)


def build(path="../data/panel95.npz", out="../data/rounds.npz"):
    z = np.load(path, allow_pickle=True)
    dates, V, O, H, L, C, raw, dv = pd.DatetimeIndex(z["dates"]), *[z[k] for k in ("valid", "o", "h", "l", "c", "raw", "dv")]
    C = np.where(V, C, np.nan).astype(np.float32)
    a, b = pd.read_pickle("../data/index_old.pkl")["SPY"].adj, pd.read_pickle("../data/index.pkl")["SPY"].adj
    d0 = b.index[b.index >= "2010-01-04"][0]
    spy = pd.concat([a[a.index < d0] * (b[d0] / a[d0]), b[b.index >= d0]]).reindex(dates)
    assert spy.notna().all()
    rows = np.flatnonzero(decision_mask(dates))
    tr, _ = truerange(H, L, C, V)
    tr[~np.isfinite(tr)] = 0
    atr = wilder(tr, V, 14)
    S = signal_rows(C, H, dv, V, spy.values.astype(float), rows, len(SIGNALS) + len(EXTRA))
    mdv = S[len(SIGNALS)]
    ok = np.isfinite(S[0]) & (raw[rows] >= 5) & np.isfinite(atr[rows])
    size = pd.DataFrame(np.where(ok, mdv, np.nan)).rank(axis=1, ascending=False).values
    U = ok & (size <= TOP)
    F = np.stack([ranks(np.where(U, S[k], np.nan)) for k in range(len(SIGNALS))])
    ff = pd.DataFrame(C).ffill().values
    T, W = len(dates), len(rows)
    entry = np.full((W, C.shape[1]), np.nan, np.float32)
    fwd, fwd60, first, week = entry.copy(), entry.copy(), entry.copy(), entry.copy()
    for w, t in enumerate(rows):
        if t + 1 < T:
            entry[w] = np.where(V[t + 1], O[t + 1], np.nan)
        if t + 20 < T:
            fwd[w] = ff[t + 20] / entry[w] - 1
        if t + 60 < T:
            fwd60[w] = ff[t + 60] / entry[w] - 1
        if w + 1 < W:
            first[w] = ff[rows[w + 1]] / entry[w] - 1
            week[w] = ff[rows[w + 1]] / ff[t] - 1
    w, i = np.nonzero(U)
    cost = np.where(mdv >= 2e8, 0.0005, np.where(mdv >= 5e7, 0.0010, np.where(mdv >= 2e7, 0.0015, 0.0025)))
    np.savez(out, w=w, i=i, X=F[:, w, i].T, up=S[len(SIGNALS) + 1][w, i] > 0, fwd=fwd[w, i], y=ranks(np.where(U, fwd, np.nan))[w, i], has_y=np.isfinite(fwd[w, i]), y60=ranks(np.where(U, fwd60, np.nan))[w, i], has_y60=np.isfinite(fwd60[w, i]), cost=cost[w, i].astype(np.float32),
             mdv=mdv[w, i], first=first, week=week, rows=rows, dates=dates.values, spy=spy.values, atr=atr)
    n = pd.Series(U.sum(1), index=dates[rows])
    print("weeks", W, "rows", len(w), "stocks per week by year", n.groupby(n.index.year).median().astype(int).to_dict())


if __name__ == "__main__":
    t = time.time()
    if not os.path.exists("../data/panel95.npz"):
        join()
    build()
    print("secs", round(time.time() - t))
