"""Weekly cross-sectional dataset for ML: rows = (last trading day of week, stock in universe)."""

import sys, time
from mlfeat import *

t = time.time()
P = load()
F = features(P)
X = ml_features(P, F)
V, O, C = P["valid"], P["o"], P["c"]
dates = P["dates"]
T, N = V.shape
Of = pd.DataFrame(np.where(V, O, np.nan)).bfill(limit=5).values.astype(np.float32)
Cf = pd.DataFrame(np.where(V, C, np.nan)).ffill().values.astype(np.float32)
wk = pd.Series(np.arange(T), index=dates).groupby(dates.to_period("W")).max().values
wk = wk[(dates[wk] >= "2011-06-01")]
ti = np.concatenate([np.full(int(F["U"][w].sum()), w) for w in wk])
si = np.concatenate([np.flatnonzero(F["U"][w]) for w in wk])
D = pd.DataFrame({"t": ti, "i": si})
for k, x in X.items():
    D[k] = x[ti, si]
G = D.groupby("t")
for k in X:
    D[k] = (G[k].rank(pct=True) - 0.5).astype("float32").fillna(0)
for h in (5, 10, 20, 40):
    ent = np.where(ti + 1 < T, Of[np.minimum(ti + 1, T - 1), si], np.nan)
    ex = np.where(ti + h < T, Cf[np.minimum(ti + h, T - 1), si], np.nan)
    D[f"y{h}"] = np.clip(ex / ent - 1, -1, 3).astype("float32")
D["cost"] = F["cost"][ti, si]
D["mdv"] = F["mdv"][ti, si]
D["up"] = C[ti, si] > F["s200"][ti, si]
D.to_parquet("../data/ds.parquet")
print(D.shape, "secs", round(time.time() - t, 1))
print(D.groupby(dates[D.t].year).size().to_dict())
