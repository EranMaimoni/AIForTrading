"""Which delisted names could have been bought by 'Strong Buy inside the 500 most liquid', and on which days do we need their bars?"""

import pandas as pd, numpy as np
from dec import *

cal = pd.read_pickle("../data/index.pkl")["SPY"].index
cal = cal[(cal >= "2018-05-01") & (cal <= "2026-12-28")]
L = pd.read_parquet("../data/liquid_sample.parquet")
L["date"] = pd.to_datetime(L.date)
L["dv"] = L.close.astype(float) * L.volume.astype(float)
k = pd.read_csv("../data/classified.csv", keep_default_na=False, na_values=[""])
kind = dict(zip(k.act_symbol, k.kind))
L = L[L.act_symbol.map(kind) == "common"].copy()
L["rk"] = L.groupby("date").dv.rank(ascending=False)
print("dv at rank 500 by year (M$)", (L[L.rk.between(495, 505)].groupby(L.date.dt.year).dv.mean() / 1e6).round().to_dict())
dead = pd.read_csv("../data/dead.csv", keep_default_na=False, na_values=[""])
dead["first"] = pd.to_datetime(dead["first"], format="mixed")
dead["last"] = pd.to_datetime(dead["last"], format="mixed")
D = dead.set_index("sym")
r = pd.read_parquet("../data/rank1.parquet")
r["date"] = pd.to_datetime(r.date)
r = r[r.act_symbol.isin(D.index) & (r.date >= "2018-05-20")]
r = r[(r.date >= r.act_symbol.map(D["first"])) & (r.date <= r.act_symbol.map(D["last"]))]
X = L[L.act_symbol.isin(D.index) & (L.rk <= 900)]
G = {s: h.date.values for s, h in X.groupby("act_symbol")}
ok = [
    s in G and (np.abs((G[s] - np.datetime64(d)).astype("timedelta64[D]").astype(int)) <= 100).any() for s, d in zip(r.act_symbol, r.date)
]
r = r[ok]
print("candidate names", r.act_symbol.nunique(), "SB weeks", len(r))
W = []
for s, h in r.groupby("act_symbol"):
    need = np.zeros(len(cal), bool)
    for d in h.date:
        t = cal.searchsorted(d)
        need[max(0, t - 25) : t + 135] = True
    need &= cal <= D["last"][s]
    W += [(s, x) for x in cal[need]]
W = pd.DataFrame(W, columns=["sym", "date"])
print("pairs", len(W), "dates", W.date.nunique(), "per date", round(len(W) / W.date.nunique(), 1))
W.to_parquet("../data/target.parquet", index=False)
print(r.act_symbol.value_counts().head(40).to_dict())
