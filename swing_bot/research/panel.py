"""Assemble the [date x symbol] panel. Prices are total-return adjusted; `raw` is the price actually quoted that day."""

import pandas as pd, numpy as np, glob, os


def build(start="2010-01-01", with_dead=True, out="../data/panel.npz"):
    cal = pd.read_pickle("../data/index.pkl")["SPY"].index
    cal = cal[(cal >= start) & (cal <= "2026-12-28")]
    fs = sorted(glob.glob("../data/yahoo/b*.parquet"))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d = d[(d.date >= start) & (d.date <= "2026-12-28")]
    d = d[d[["o", "h", "l", "c"]].gt(0).all(axis=1)]
    k = (d.adj / d.c).astype("float32")
    d["raw"] = d.c * d.sf
    d["dv"] = d.c * d.v
    for x in "ohlc":
        d[x] = d[x] * k
    d["src"] = 0
    if with_dead and os.path.exists("../data/dead_px.parquet"):
        z = pd.read_parquet("../data/dead_px.parquet")
        z = z[(z.date >= start) & (z.date <= "2026-12-28")]
        z["src"] = 1
        d = pd.concat(
            [d[["date", "sym", "o", "h", "l", "c", "raw", "dv", "src"]], z[["date", "sym", "o", "h", "l", "c", "raw", "dv", "src"]]],
            ignore_index=True,
        )
    syms = np.array(sorted(d.sym.unique()))
    si = pd.Series(np.arange(len(syms)), index=syms)
    ti = pd.Series(np.arange(len(cal)), index=cal)
    d = d[d.date.isin(cal)]
    r = ti.loc[d.date].values
    c = si.loc[d.sym].values
    P = {}
    for x in ["o", "h", "l", "c", "raw", "dv"]:
        a = np.full((len(cal), len(syms)), np.nan, np.float32)
        a[r, c] = d[x].values.astype("float32")
        P[x] = a
    v = np.isfinite(P["o"]) & np.isfinite(P["c"])
    # repair impossible bars
    P["h"] = np.fmax(P["h"], np.fmax(P["o"], P["c"]))
    P["l"] = np.fmin(P["l"], np.fmin(P["o"], P["c"]))
    src = np.zeros(len(syms), np.int8)
    src[c] = d.src.values
    np.savez(out, valid=v, dates=cal.values, syms=syms, src=src, **P)
    print("panel", v.shape, "cells", int(v.sum()), "dead", int(src.sum()))


if __name__ == "__main__":
    build()
