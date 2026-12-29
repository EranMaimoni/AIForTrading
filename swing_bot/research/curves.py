"""Equity curves for the report: the build period and the one-shot 2026 test, each starting with $10,000 and an empty book."""

from final import *

L = LabF()
F = L.F
S = L.pool("SB500")
B = L.pool("big500")
wk = streak(L)
KM = wk * 1e4 - np.nan_to_num(L.dr, nan=1e4)
out = {}
for tag, a, z in (("build", "2018-07-02", "2025-12-31"), ("test", "2026-01-02", "2026-12-28")):
    d = L.dates[(L.dates >= a) & (L.dates <= z)]
    C = {
        "v10": L.many(L.score(S, KM), a, z, n=1, mode=0, **K)[1][0],
        "v11": L.many(L.score(S, -F["vol63"]), a, z, n=1, mode=0, **K)[1][0],
        "list": L.many(L.score(S), a, z, n=400, mode=1, **K)[1].mean(0),
        "random": L.many(L.score(B), a, z, n=400, mode=1, **K)[1].mean(0),
        "spy": (10000 * L.spy.loc[d] / L.spy.loc[d[0]]).values,
    }
    X = pd.DataFrame(C, index=d)
    print(tag, {k: (round(X[k].iloc[-1]), f"{100*(X[k].iloc[-1]/1e4-1):.1f}%", f"DD {100*(X[k]/X[k].cummax()-1).min():.0f}%") for k in X})
    Y = X.iloc[::5] if tag == "build" else X
    if Y.index[-1] != X.index[-1]:
        Y = pd.concat([Y, X.iloc[[-1]]])
    out[tag] = {"dates": [str(x.date()) for x in Y.index], **{k: [round(float(v), 1) for v in Y[k]] for k in Y}}
json.dump(out, open("../chart/curves.json", "w"))
