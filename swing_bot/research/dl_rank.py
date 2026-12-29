import pandas as pd, time, sys
from concurrent.futures import ThreadPoolExecutor
from dolt import q

which = sys.argv[1]
per = int(sys.argv[2])
out = sys.argv[3]
ds = sorted(pd.read_csv("../data/rankdates.csv").date.unique())
ds = [d[:10] for d in ds]
B = [ds[i : i + per] for i in range(0, len(ds), per)]


def f(b):
    r = q(
        "earnings",
        "select date,act_symbol,`rank`,value,growth,momentum,vgm from rank_score where date in ("
        + ",".join(f"'{d}'" for d in b)
        + f") and `rank`='{which}'",
        tries=8,
    )
    if r is not None and r["status"] == "RowLimit" and len(b) > 1:
        o = [f([d]) for d in b]
        return {
            "status": "Success" if all(z and z["status"] == "Success" for z in o) else "PART",
            "rows": [k for z in o if z for k in z["rows"]],
        }
    return r


t = time.time()
rows = []
bad = 0
with ThreadPoolExecutor(7) as x:
    for k, r in enumerate(x.map(f, B)):
        if r is None or r["status"] != "Success":
            bad += 1
            print("bad", B[k], r and r["status"], flush=True)
        if r:
            rows += r["rows"]
        if k % 20 == 0:
            print(k, len(B), len(rows), round(time.time() - t), flush=True)
pd.DataFrame(rows).to_parquet(out)
print("DONE", len(rows), "bad", bad)
