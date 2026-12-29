"""Names that were liquid at some point but are not in the Yahoo panel; drop pure ticker renames (same price and volume as a survivor)."""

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
k["last_seen"] = pd.to_datetime(k.last_seen)
kind = dict(zip(k.act_symbol, k.kind))
seen = dict(zip(k.act_symbol, k.last_seen))
name = dict(zip(k.act_symbol, k.security_name))
L["kind"] = L.act_symbol.map(kind)
print(L.kind.value_counts(dropna=False).to_dict())
A = L[(L.kind == "common")]
inpanel = A.act_symbol.isin(si)
D = A[~inpanel].copy()
print("liquid common names", A.act_symbol.nunique(), "not in Yahoo panel", D.act_symbol.nunique())
# symbols in the panel whose Yahoo series does not cover the sample date (ticker reused): treat the old company as gone too
Q = A[inpanel].copy()
ti = dates.searchsorted(Q.date.values)
Q["yr"] = [raw[t, si[s]] if t < len(dates) and dates[t] == d else np.nan for t, s, d in zip(ti, Q.act_symbol, Q.date)]
mis = Q[~(np.abs(Q.yr / Q.close - 1) < 0.02)]
g = mis.groupby("act_symbol").size() / Q.groupby("act_symbol").size()
g = g.dropna()
print("panel names with any price mismatch", len(g), "of", Q.act_symbol.nunique(), " >50% mismatch", (g > 0.5).sum())
print(mis.assign(r=mis.yr / mis.close).r.describe().round(3).to_dict())
print("mismatch examples", mis.head(8)[["date", "act_symbol", "close", "yr"]].to_string())
# rename detection
rn = {}
for d, h in D.groupby("date"):
    t = dates.searchsorted(d)
    if t >= len(dates) or dates[t] != d:
        continue
    p = raw[t]
    v = dv[t] / raw[t]
    for s, c, vol in zip(h.act_symbol, h.close, h.volume):
        m = np.flatnonzero((np.abs(p - c) < 0.006 * max(1, c / 100)) & (np.abs(v / vol - 1) < 0.03))
        rn.setdefault(s, []).append(tuple(m))
ren = {}
for s, ms in rn.items():
    c = pd.Series([x for m in ms for x in m]).value_counts()
    if len(c) and c.iloc[0] >= 0.6 * len(ms):
        ren[s] = syms[c.index[0]]
print("renames", len(ren), list(ren.items())[:25])
D = D[~D.act_symbol.isin(ren)]
g = D.groupby("act_symbol")
X = pd.DataFrame({"first": g.date.min(), "last": g.date.max(), "n": g.size(), "mx": (D.close * D.volume).groupby(D.act_symbol).max() / 1e6})
X["last_seen"] = X.index.map(seen)
X["name"] = X.index.map(name)
X = X[X.mx >= 10]
X["first"] = X["first"] - pd.Timedelta(days=400)
X["last"] = X["last_seen"].fillna(X["last"]) + pd.Timedelta(days=3)
X.index.name = "sym"
print(
    "to download",
    len(X),
    "approx rows",
    int(((X["last"].clip(upper=dates[-1]) - X["first"].clip(lower=pd.Timestamp("2018-05-01"))).dt.days * 252 / 365).clip(lower=0).sum()),
)
X.reset_index().to_csv("../data/dead.csv", index=False)
print(X.sample(12, random_state=3)[["last_seen", "mx", "name"]].to_string())
pd.Series(ren).to_csv("../data/renames.csv")
