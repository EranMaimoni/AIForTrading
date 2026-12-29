"""Add companies whose old ticker is now used by someone else (Yahoo shows the newer company)."""

import pandas as pd, numpy as np

z = np.load("../data/panel.npz", allow_pickle=True)
dates = pd.DatetimeIndex(z["dates"])
syms = z["syms"]
raw = z["raw"]
dv = z["dv"]
si = {s: i for i, s in enumerate(syms)}
L = pd.read_parquet("../data/liquid_sample.parquet")
L["date"] = pd.to_datetime(L.date)
L["close"] = L.close.astype(float)
L["volume"] = L.volume.astype(float)
k = pd.read_csv("../data/classified.csv", keep_default_na=False, na_values=[""])
kind = dict(zip(k.act_symbol, k.kind))
Q = L[(L.act_symbol.map(kind) == "common") & L.act_symbol.isin(si)].copy()
ti = dates.searchsorted(Q.date.values)
Q["yr"] = [raw[t, si[s]] if t < len(dates) and dates[t] == d else np.nan for t, s, d in zip(ti, Q.act_symbol, Q.date)]
m = Q[~(np.abs(Q.yr / Q.close - 1) < 0.02)]
add = []
ren = 0
split_like = 0
for s, h in m.groupby("act_symbol"):
    n = len(h)
    tot = (Q.act_symbol == s).sum()
    if n < 2 and tot > 6:
        continue
    # is it the same company with a data glitch? ratio constant -> unadjusted split; skip
    r = (h.yr / h.close).dropna()
    if len(r) >= 2 and r.std() / r.mean() < 0.05:
        split_like += 1
        continue
    # is it a rename of another survivor?
    c = []
    for d, cl, v in zip(h.date, h.close, h.volume):
        t = dates.searchsorted(d)
        vv = dv[t] / raw[t]
        c += list(np.flatnonzero((np.abs(raw[t] - cl) < 0.006 * max(1, cl / 100)) & (np.abs(vv / v - 1) < 0.03)))
    vc = pd.Series(c, dtype=object).value_counts()
    if len(vc) and vc.iloc[0] >= 0.6 * n:
        ren += 1
        continue
    if (h.close * h.volume).max() < 1e7:
        continue
    add.append(
        dict(
            sym=s,
            first=h.date.min() - pd.Timedelta(days=400),
            last=h.date.max() + pd.Timedelta(days=62),
            n=n,
            mx=(h.close * h.volume).max() / 1e6,
            last_seen=pd.NaT,
            name="(reused ticker) " + s,
        )
    )
A = pd.DataFrame(add)
print("reused tickers added", len(A), "renames", ren, "split-like", split_like, A.sym.tolist()[:60])
D = pd.read_csv("../data/dead.csv", keep_default_na=False, na_values=[""])
D = D[~D.sym.isin(A.sym)]
pd.concat([D, A], ignore_index=True).to_csv("../data/dead.csv", index=False)
A.to_csv("../data/reused.csv", index=False)
