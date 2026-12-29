"""One-shot test of the frozen v1.0 rules (commit 566ac7c) on 2026."""

from final import *

L = LabF()
o = show(L, "2026-01-02", "2026-12-28", 400)
import pickle

pickle.dump({k: (m[1], m[2]) for k, m in o.items()}, open("../data/holdout.pkl", "wb"))
d = L.dates[(L.dates >= "2026-01-02") & (L.dates <= "2026-12-28")]
Q = {k: pd.Series(m[1].mean(0), index=d) for k, m in o.items()}
Q["SPY"] = 10000 * L.spy.loc[d] / L.spy.loc[d[0]]
X = pd.DataFrame(Q)
print("\nby quarter %")
q = X.resample("QE").last()
q = pd.concat([X.iloc[[0]], q])
print((100 * q.pct_change().dropna()).round(1).to_string())
TI, TE, TX, TR, TW, NN = o["main"][2]
n = NN[0]
t = pd.DataFrame(dict(sym=L.P["syms"][TI[0, :n]], entry=L.dates[TE[0, :n]], exit=L.dates[TX[0, :n]], ret=100 * TR[0, :n], why=TW[0, :n]))
print("main trades", n, "by reason", t.groupby("why").ret.agg(["size", "mean"]).round(1).to_dict())
print(t.sort_values("ret").head(6).to_string())
print(t.sort_values("ret").tail(6).to_string())
