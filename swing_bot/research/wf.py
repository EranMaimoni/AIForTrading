"""Walk-forward ML ranking. Train on the previous `win` years (labels fully realised before the test year), test on the next year."""

import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge

dates = pd.DatetimeIndex(np.load("../data/panel.npz", allow_pickle=True)["dates"])
D = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "../data/ds.parquet")
last = int(sys.argv[2]) if len(sys.argv) > 2 else 2025
H = int(sys.argv[3]) if len(sys.argv) > 3 else 10
meta = {"t", "i", "y5", "y10", "y20", "y40", "cost", "mdv", "up"}
fx = [c for c in D.columns if c not in meta]
D["yr"] = dates[D.t].year
y = f"y{H}"
D = D[np.isfinite(D[y])].copy()
D["lab"] = (D.groupby("t")[y].rank(pct=True) - 0.5).astype("float32")
out = []
t0 = time.time()
for Y in range(2018, last + 1):
    te = D[D.yr == Y]
    t_first = te.t.min()
    tr = D[(D.yr >= Y - 6) & (D.t + H + 1 < t_first)]
    m = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=2000,
        subsample=0.5,
        subsample_freq=1,
        colsample_bytree=0.4,
        reg_lambda=10,
        n_jobs=4,
        verbose=-1,
        random_state=0,
    ).fit(tr[fx], tr.lab)
    r = Ridge(alpha=1e4).fit(tr[fx], tr.lab)
    o = te[["t", "i", "y5", "y10", "y20", "y40", "cost", "mdv", "up", "yr"]].copy()
    o["gbm"] = m.predict(te[fx])
    o["lin"] = r.predict(te[fx])
    out.append(o)
O = pd.concat(out)
O.to_parquet("../data/wf.parquet")
print("secs", round(time.time() - t0))
O["ens"] = O.groupby("t").gbm.rank(pct=True) + O.groupby("t").lin.rank(pct=True)


def rep(col, k=20):
    rows = []
    for Y, g in O.groupby("yr"):
        ic = g.groupby("t").apply(lambda z: z[col].corr(z[y], method="spearman"), include_groups=False)
        top = g[g.groupby("t")[col].rank(ascending=False) <= k]
        dec = g[g.groupby("t")[col].rank(pct=True) > 0.9]
        bot = g[g.groupby("t")[col].rank(pct=True) <= 0.1]
        b = g.groupby("t")[y].mean()
        rows.append(
            (
                Y,
                round(ic.mean(), 4),
                round(ic.mean() / ic.std() * np.sqrt(len(ic) / max(1, H / 5)), 1),
                round(100 * (top.groupby("t")[y].mean() - b).mean(), 2),
                round(100 * (dec.groupby("t")[y].mean() - b).mean(), 2),
                round(100 * (bot.groupby("t")[y].mean() - b).mean(), 2),
                round(200 * top.cost.mean(), 2),
            )
        )
    R = pd.DataFrame(rows, columns=["yr", "IC", "t(IC)", f"top{k} ex%", "top10% ex%", "bot10% ex%", "rt cost%"]).set_index("yr")
    print(col, f"horizon {H}d")
    print(R.to_string())
    print("mean", R.mean().round(3).to_dict())


for c in ["gbm", "lin", "ens"]:
    rep(c)
