"""Forward returns of each raw signal over fixed horizons, in excess of the same-day universe average (no stops yet)."""

import sys, time
from load import *

t = time.time()
P = load()
F = features(P)
S = signals(P, F)
print("feat secs", round(time.time() - t, 1))
V, O, C = P["valid"], P["o"], P["c"]
dates = P["dates"]
T, N = V.shape
Of = pd.DataFrame(np.where(V, O, np.nan)).bfill(limit=5).values.astype(np.float32)
Cf = pd.DataFrame(np.where(V, C, np.nan)).ffill().values.astype(np.float32)
per = {
    "12-18H1": ("2012-01-01", "2018-06-30"),
    "18H2-21": ("2018-07-01", "2021-12-31"),
    "22-23": ("2022-01-01", "2023-12-31"),
    "24-25": ("2024-01-01", "2025-12-31"),
}
rows = []
for h in (5, 10, 20, 60):
    fr = np.full((T, N), np.nan, np.float32)
    fr[: T - 1 - h] = Cf[h : T - 1][:] / Of[1 : T - h] - 1 if False else np.nan
    ent = np.full((T, N), np.nan, np.float32)
    ent[:-1] = Of[1:]
    ex = np.full((T, N), np.nan, np.float32)
    ex[:-h] = Cf[h:]
    fr = ex / ent - 1
    fr = np.clip(fr, -1, 3)
    base = np.nanmean(np.where(F["U"], fr, np.nan), axis=1)
    for k, s in S.items():
        if k == "R_universe":
            continue
        m = s & np.isfinite(fr)
        x = np.where(m, fr - base[:, None], np.nan)
        for pn, (a, b) in per.items():
            w = (dates >= a) & (dates <= b)
            n = int(m[w].sum())
            if n < 50:
                continue
            dm = np.nanmean(x[w], axis=1)
            cnt = m[w].sum(axis=1)
            ok = np.isfinite(dm)
            ev = np.nanmean(x[w])  # per-trade
            # t-stat from non-overlapping blocks of h days
            g = pd.Series(np.where(ok, dm, np.nan)).groupby(np.arange(len(dm)) // max(h, 5)).mean().dropna()
            tt = g.mean() / g.std() * np.sqrt(len(g)) if len(g) > 5 else np.nan
            rows.append((k, h, pn, n, round(100 * ev, 2), round(100 * g.mean(), 2), round(tt, 1)))
R = pd.DataFrame(rows, columns=["sig", "h", "per", "n", "ex_trade%", "ex_day%", "t"])
pv = R.pivot_table(index=["sig", "h"], columns="per", values=["ex_trade%", "t"], sort=False)
print(pv.to_string())
print(R[R.h == 5].pivot_table(index="sig", columns="per", values="n", sort=False).to_string())
print("secs", round(time.time() - t, 1))
