"""Protocol 40, after the results: the same seventy-two combinations from three starting years, without weights.

    python winners_combinations_since.py DATA_A DATA_B DEAD
"""
import textwrap

import numpy as np
import pandas as pd

import winners_combinations as X

src = open(X.__file__).read()
exec(textwrap.dedent(src[src.index("    parts = [R.load"):src.index("    index = W.calendar")]), X.__dict__)  # the same seventy-two, built by the same lines
W, C, P = X.W, X.C, X.P
index = W.calendar(W.index).loc["1997":]; out = {}
for since in (2017, 2009, 1998):
    rows = {}
    for k, c in {**C, ("S&P 500", "", "", "", ""): index}.items():
        x, i = c.loc[str(since):], index.loc[str(since):].iloc[:, 0]; y, iy = x.groupby(x.index.year).prod(), i.groupby(i.index.year).prod(); w = x.cumprod()
        net = np.median([P.after_tax(y[s].to_numpy(), iy.to_numpy(), 0 if k[0] == "S&P 500" else 1) for s in y]) ** (1 / len(y)) - 1
        rows[k] = {"year": 100 * (np.median(w.iloc[-1]) ** (252 / len(w)) - 1), "net": 100 * net, "fall": 100 * np.median((w / w.cummax() - 1).min()), "ratio": np.median(np.log(x).mean() / np.log(x).std()) * 252 ** 0.5, "worst_year": 100 * np.median(y.min() - 1)}
    F = pd.DataFrame(rows).T; F["n_net"], F["n_ratio"] = F["net"].rank(ascending=False), F["ratio"].rank(ascending=False); out[since] = F
pd.set_option("display.width", 220)
for since, F in out.items():
    print("\nSINCE", since, "index:", F.loc["S&P 500"].iloc[0].round(2).to_dict()); print("by return after tax\n", F.nlargest(6, "net").round(2).to_string()); print("by return per risk\n", F.nlargest(5, "ratio").round(2).to_string())
    safe = F[F["fall"] >= F.loc["S&P 500"]["fall"].iloc[0] - 2]; print("best return with a fall like the index or smaller\n", safe.nlargest(4, "net").round(2).to_string())
R_ = pd.concat({s: F["n_net"] for s, F in out.items()}, axis=1); Q = pd.concat({s: F["ratio"] for s, F in out.items()}, axis=1).rank(ascending=False)
print("\nbest average place, return\n", R_.assign(mean=R_.mean(axis=1), worst=R_.max(axis=1)).nsmallest(8, "mean").to_string()); both = ((R_ + Q) / 2); print("\nbest average place, return and return per risk\n", both.assign(mean=both.mean(axis=1)).nsmallest(8, "mean").round(1).to_string())
pick = [("own", "none", 4, "target", "none"), ("own", "year", 4, "target", "none"), ("own", "year", 4, "equal", "none"), ("own", "none", 4, "equal", "none"), ("own", "none", 1, "equal", "none"), ("own", "month", 4, "target", "none"), ("hold", "none", 1, "equal", "none"), ("own", "year", 4, "target", "index")]
print(pd.concat({s: F.reindex(pick)[["year", "net", "fall", "n_net"]] for s, F in out.items()}, axis=1).round(1).to_string())

apart, falls = {}, {}
for a, b in (("1998", "2008"), ("2009", "2016"), ("2017", "2026")):
    i = index.loc[a:b].iloc[:, 0]; iy = i.groupby(i.index.year).prod().to_numpy()
    for k, c in {**C, ("S&P 500", "", "", "", ""): index}.items():
        x = c.loc[a:b]; y, w = x.groupby(x.index.year).prod(), x.cumprod()
        apart.setdefault(a, {})[k] = 100 * (np.median([P.after_tax(y[s].to_numpy(), iy, 0 if k[0] == "S&P 500" else 1) for s in y]) ** (1 / len(y)) - 1); falls.setdefault(a, {})[k] = 100 * np.median((w / w.cummax() - 1).min())
A, B = pd.DataFrame(apart), pd.DataFrame(falls); ix = A.loc["S&P 500"].iloc[0]; G = A.drop("S&P 500"); N = G.rank(ascending=False)
print("\nperiods apart, after tax, index", ix.round(1).to_dict(), B.loc["S&P 500"].iloc[0].round(0).to_dict()); print(pd.concat({"net": G, "fall": B, "place": N}, axis=1).reindex(pick).round(1).to_string())
for a in G: print("best in", a, [(k, round(v, 1)) for k, v in G[a].nlargest(3).items()])
print("rank correlation between periods\n", G.corr(method="spearman").round(2).to_string()); print("beat the index in all three:", int((G > ix).all(axis=1).sum()), "of 72"); print("best average place\n", N.assign(mean=N.mean(axis=1)).nsmallest(6, "mean").round(1).to_string())
