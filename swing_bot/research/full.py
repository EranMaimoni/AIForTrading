"""Panel 2016-06..2026-12: all current stocks + the delisted companies that 'Strong Buy in the 500 most liquid' could have bought."""

import json, glob, os, sys, time
import mkpx
from p3 import *


def tgt_rows():
    out = []
    names = set(pd.read_parquet("../data/target.parquet").sym)
    for f in glob.glob("../data/tgt/*.json"):
        x = json.load(open(f))
        out += json.loads(x) if x else []
    for f in glob.glob("../data/deadday/*.json"):
        j = json.load(open(f))
        ds = os.path.basename(f)[:10]
        if j["x"]:
            out += [[ds, *r] for r in json.loads(j["x"]) if r[0] in names]
    d = pd.DataFrame(out, columns=["date", "sym", "o", "h", "l", "c", "v"])
    d["date"] = pd.to_datetime(d.date.astype(str).str[:10])
    for k in "ohlcv":
        d[k] = pd.to_numeric(d[k], errors="coerce")
    d = d[(d[["o", "h", "l", "c"]] > 0).all(axis=1) & (d.v >= 0)].drop_duplicates(["sym", "date"])
    D = pd.read_csv("../data/dead.csv", keep_default_na=False, na_values=[""]).set_index("sym")
    lo = pd.to_datetime(D["first"], format="mixed")
    hi = pd.to_datetime(D["last"], format="mixed")
    return d[(d.date >= d.sym.map(lo)) & (d.date <= d.sym.map(hi))]


def build(start="2016-06-01", out="../data/panel_full.npz"):
    z = np.load("../data/panel.npz", allow_pickle=True)
    dates = pd.DatetimeIndex(z["dates"])
    syms = z["syms"]
    k = dates >= start
    d = tgt_rows()
    d = mkpx.separate(d, dates, syms, z["raw"], z["dv"])
    d, bad = mkpx.drop_dupes(d, dates, syms, z["raw"], z["dv"])
    x = mkpx.adjust(d)
    h = mkpx.haircuts(x, dates[-1])
    h.to_csv("../data/hair.csv", index=False)
    # isolated weekly bars are useless for daily stops: keep only stretches of daily data
    ti = pd.Series(np.arange(len(dates)), index=dates)
    x = x.sort_values(["sym", "date"])
    x["t"] = ti.loc[x.date].values
    g = x.groupby("sym").t
    near = (g.diff() <= 2) | (-g.diff(-1) <= 2)
    print("isolated bars dropped", int((~near).sum()))
    x = x[near]
    names = sorted(x.sym.unique())
    ix = {s: j for j, s in enumerate(names)}
    dd = dates[k]
    T = len(dd)
    off = np.flatnonzero(k)[0]
    r = x.t.values - off
    ok = r >= 0
    r = r[ok]
    x = x[ok]
    c = x.sym.map(ix).values
    P = {}
    for f in ("o", "h", "l", "c", "raw", "dv"):
        m = np.full((T, len(names)), np.nan, np.float32)
        m[r, c] = x[f].values
        P[f] = np.hstack([z[f][k], m])
    P["h"] = np.fmax(P["h"], np.fmax(P["o"], P["c"]))
    P["l"] = np.fmin(P["l"], np.fmin(P["o"], P["c"]))
    L = pd.read_parquet("../data/liquid_sample.parquet")
    fs = pd.to_datetime(L.date).groupby(L.act_symbol).min()
    first = np.array([(fs.get(s.replace(".old", ""), pd.Timestamp("2018-05-01"))) for s in names], dtype="datetime64[ns]")
    np.savez(
        out,
        valid=np.isfinite(P["o"]) & np.isfinite(P["c"]),
        dates=dd.values,
        syms=np.r_[syms, np.array(names, dtype=object)],
        src=np.r_[np.zeros(len(syms), np.int8), np.ones(len(names), np.int8)],
        first=np.r_[np.full(len(syms), np.datetime64("NaT"), dtype="datetime64[ns]"), first],
        **P
    )
    print("panel", T, len(syms) + len(names), "delisted companies", len(names))
    print(h[h.hair > 0].to_string())


class LabF(Lab3):
    """Lab3 on the full panel; delisted names have short windows of bars, so their listing age comes from first sight in the liquidity samples"""

    def __init__(s, path="../data/panel_full.npz", with_dead=True):
        import port

        z = np.load(path, allow_pickle=True)
        first = z["first"]
        src = z["src"]
        keep = features

        def feats2(P):
            if not with_dead:
                P["valid"][:, src == 1] = False
            F = keep(P)
            j = np.flatnonzero(src == 1)
            old = (P["dates"].values[:, None] >= (first[j] + np.timedelta64(365, "D"))) | (first[j] <= np.datetime64("2018-07-20"))
            F["age"][:, j] = np.where(old, 999, 0)
            F["U"][:, j] = P["valid"][:, j] & (P["raw"][:, j] >= 5) & (F["mdv"][:, j] >= 1e7) & old & np.isfinite(F["atr"][:, j])
            return F

        port.features = feats2
        try:
            super().__init__(path)
        finally:
            port.features = keep


if __name__ == "__main__":
    t = time.time()
    build()
    print("secs", round(time.time() - t))
