"""Zacks 'Strong Buy' list, point in time (weekly snapshots). Entry: first open strictly after the snapshot date."""

import sys, time, glob
from load import *


def ladder(path, P, lag=0):
    r = pd.read_parquet(path)
    r["date"] = pd.to_datetime(r.date)
    si = pd.Series(np.arange(len(P["syms"])), index=P["syms"])
    rn = pd.read_csv("../data/renames.csv")
    rn = dict(zip(rn.iloc[:, 0], rn.iloc[:, 1]))
    r["act_symbol"] = [s if s in si.index else rn.get(s, s) for s in r.act_symbol]
    r = r.drop_duplicates(["date", "act_symbol"])
    r = r[r.act_symbol.isin(si.index)].copy()
    r["i"] = si.loc[r.act_symbol].values
    r["t"] = P["dates"].searchsorted(r.date.values, side="right") - 1 + lag  # last completed session on or before the snapshot date
    return r[r.t < len(P["dates"]) - 1]


if __name__ == "__main__":
    t = time.time()
    P = load(sys.argv[1] if len(sys.argv) > 1 else "../data/panel.npz")
    F = features(P)
    V, O, C = P["valid"], P["o"], P["c"]
    dates = P["dates"]
    T, N = V.shape
    lag = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    r = ladder("../data/rank1.parquet", P, lag)
    print("snap rows matched", len(r), "names/snapshot in panel", round(r.groupby("date").size().mean(), 0))
    Of = pd.DataFrame(np.where(V, O, np.nan)).bfill(limit=5).values.astype(np.float32)
    Cf = pd.DataFrame(np.where(V, C, np.nan)).ffill().values.astype(np.float32)
    m = F["mdv"]
    tiers = {
        "dv>=10M": F["U"],
        "dv>=50M": F["U"] & (m >= 5e7),
        "dv 2-10M": V & (P["raw"] >= 4) & (m >= 2e6) & (m < 1e7) & (F["age"] >= 253),
    }
    prev = r[["date", "i"]].copy()
    ds = np.array(sorted(r.date.unique()))
    nx = pd.Series(ds[1:], index=ds[:-1])
    prev = prev[prev.date.isin(nx.index)]
    prev["date"] = nx.loc[prev.date].values
    prev["old"] = 1
    r = r.merge(prev, on=["date", "i"], how="left")
    r["new"] = r.old.isna()
    per = {
        "17-21": ("2017-10-01", "2021-12-31"),
        "22-23": ("2022-01-01", "2023-12-31"),
        "24-25": ("2024-01-01", "2025-12-31"),
        "all<=25": ("2017-10-01", "2025-12-31"),
    }
    rows = []
    for tn, U in tiers.items():
        for h in (5, 10, 20, 60):
            ent = np.full((T, N), np.nan, np.float32)
            ent[:-1] = Of[1:]
            ex = np.full((T, N), np.nan, np.float32)
            ex[:-h] = Cf[h:]
            fr = np.clip(ex / ent - 1, -1, 3)
            tt = np.array(sorted(r.t.unique()))
            base = pd.Series(np.nanmean(np.where(U[tt], fr[tt], np.nan), axis=1), index=tt)
            q = r[U[r.t, r.i]].copy()
            q["f"] = fr[q.t, q.i]
            q = q[np.isfinite(q.f)]
            q["x"] = q.f - base.loc[q.t].values
            q["mr"] = F["momrk"][q.t, q.i]
            q["up"] = C[q.t, q.i] > F["s200"][q.t, q.i]
            subs = {"SB": q, "SB new": q[q.new], "SB VGM A/B": q[q.vgm.isin(["A", "B"])], "SB mom A": q[q.momentum == "A"]}
            if tn != "dv 2-10M":
                subs["SB top30% mom"] = q[q.mr >= 0.7]
            for sn, s in subs.items():
                for pn, (a, b) in per.items():
                    w = s[(s.date >= a) & (s.date <= b)]
                    if len(w) < 100:
                        continue
                    g = w.groupby("t").x.mean()
                    k = max(1, h // 5)
                    bl = g.groupby(np.arange(len(g)) // k).mean()
                    rows.append(
                        (
                            tn,
                            sn,
                            h,
                            pn,
                            round(100 * g.mean(), 2),
                            round(bl.mean() / bl.std() * np.sqrt(len(bl)), 1),
                            round(len(w) / w.t.nunique()),
                        )
                    )
    R = pd.DataFrame(rows, columns=["tier", "sub", "h", "per", "ex%", "t", "n/wk"])
    print(R.pivot_table(index=["tier", "sub", "h"], columns="per", values=["ex%", "t"], sort=False).to_string())
    print("secs", round(time.time() - t))
