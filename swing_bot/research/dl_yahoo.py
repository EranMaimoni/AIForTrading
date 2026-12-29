"""Download daily history for every current common stock from Yahoo -> one parquet per batch."""

import sys, time, os, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from yahoo import fetch

syms = [l.strip() for l in open("../data/cur_syms.txt") if l.strip()]
os.makedirs("../data/yahoo", exist_ok=True)
stat = {}


def one(s):
    st, df = fetch(s, "2010-01-01", "2026-12-29")
    return s, st, df


B = 300
t = time.time()
for i in range(0, len(syms), B):
    f = f"../data/yahoo/b{i:05d}.parquet"
    if os.path.exists(f):
        continue
    out = []
    with ThreadPoolExecutor(6) as x:
        for s, st, df in x.map(one, syms[i : i + B]):
            stat[s] = st
            if df is not None and len(df):
                df = df.astype("float32")
                df["sym"] = s
                df.index.name = "date"
                out.append(df.reset_index())
    pd.concat(out, ignore_index=True).to_parquet(f)
    bad = sum(v != "ok" for v in stat.values())
    print(i + B, "/", len(syms), "bad", bad, "secs", round(time.time() - t), flush=True)
pd.Series(stat).to_csv("../data/yahoo_status.csv")
print("DONE", pd.Series(stat).value_counts().head(10).to_dict())
