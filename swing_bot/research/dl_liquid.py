"""Which names were ever liquid? sample one day every ~2 months since mid-2018; page by symbol range (1000-row API cap)."""

import pandas as pd, time
from concurrent.futures import ThreadPoolExecutor
from dolt import q

cal = pd.read_pickle("../data/index.pkl")["SPY"].index
cal = cal[(cal >= "2018-05-01") & (cal < "2026-12-29")]
days = [cal[i] for i in range(0, len(cal), 42)]
days = [str(d.date()) for d in days]
CUT = ["", "AS", "BRK", "CLF", "DHI", "EQT", "GBX", "HRL", "KEX", "MAT", "NEM", "PBF", "RCL", "SNA", "TPR", "VRSN", "~"]


def get(a):
    d, lo, hi = a
    r = q(
        "stocks",
        f"select act_symbol,close,volume from ohlcv where date='{d}' and act_symbol>='{lo}' and act_symbol<'{hi}' and close>=4 and close*volume>=5000000",
        tries=6,
    )
    return d, lo, hi, r


# 5 ranges per day are enough to stay under 1000 rows
R = [("", "CP"), ("CP", "GO"), ("GO", "NEE"), ("NEE", "SHO"), ("SHO", "~")]
jobs = [(d, l, h) for d in days for l, h in R]
t = time.time()
rows = []
bad = []
with ThreadPoolExecutor(18) as x:
    for k, (d, l, h, r) in enumerate(x.map(get, jobs)):
        if r is None or r["status"] != "Success":
            bad.append((d, l, h, None if r is None else r["status"]))
        if r:
            rows += [dict(date=d, **z) for z in r["rows"]]
        if k % 25 == 0:
            print(k, len(jobs), len(rows), "bad", len(bad), round(time.time() - t), flush=True)
df = pd.DataFrame(rows)
df.to_parquet("../data/liquid_sample.parquet")
print("DONE", len(df), df.act_symbol.nunique(), "bad", bad)
