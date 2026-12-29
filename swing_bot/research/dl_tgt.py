import pandas as pd, json, os, sys, time, threading, requests, hashlib
from concurrent.futures import ThreadPoolExecutor

W = int(sys.argv[1])
B = int(sys.argv[2])
OUT = "../data/tgt/"
T = pd.read_parquet("../data/target.parquet")
T["date"] = T.date.astype(str).str[:10]
have = set()
for f in os.listdir("../data/deadday"):
    if f.endswith(".json") and json.load(open("../data/deadday/" + f))["mode"] == "pk":
        have.add(f[:10])
for f in os.listdir(OUT):
    x = json.load(open(OUT + f)) if f.endswith(".json") else None
    if x:
        have |= {str(r[0])[:10] for r in json.loads(x)}
T = T[~T.date.isin(have)]
G = T.groupby("date").sym.apply(set)
ds = sorted(G.index, reverse=True)
print("dates still needed", len(ds), flush=True)
jobs = []
for a in range(0, len(ds), B):
    d = ds[a : a + B]
    jobs.append((d, sorted(set().union(*[G[x] for x in d]))))
loc = threading.local()
t0 = time.time()
n = [0, 0]


def one(j, depth=0):
    d, s = j
    key = hashlib.md5(("|".join(d) + "#" + "|".join(s)).encode()).hexdigest()
    f = OUT + key + ".json"
    if os.path.exists(f):
        n[0] += 1
        return
    if not hasattr(loc, "s"):
        loc.s = requests.Session()
        loc.s.headers["User-Agent"] = "research-script"
    sql = (
        "select json_arrayagg(json_array(date,act_symbol,open,high,low,close,volume)) x from ohlcv where date in ("
        + ",".join(f"'{x}'" for x in d)
        + ") and act_symbol in ("
        + ",".join("'" + x + "'" for x in s)
        + ")"
    )
    for a in range(30):
        t = time.time()
        try:
            r = loc.s.get("https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/master", params={"q": sql}, timeout=62).json()
            st = r.get("query_execution_status")
        except Exception as e:
            st = repr(e)[:60]
            r = {}
        if st == "Success":
            json.dump(r["rows"][0]["x"] if r["rows"] else None, open(f + ".tmp", "w"))
            os.replace(f + ".tmp", f)
            n[0] += 1
            print(
                d[0],
                len(d),
                "x",
                len(s),
                round(time.time() - t, 1),
                "done",
                n[0],
                "/",
                len(jobs),
                "fail",
                n[1],
                round(time.time() - t0),
                flush=True,
            )
            return
        n[1] += 1
        print("FAIL", d[0], st, round(time.time() - t, 1), flush=True)
        if a >= 1 and len(d) > 1:
            h = len(d) // 2
            one((d[:h], s))
            one((d[h:], s))
            return
        time.sleep(2 + 2 * a)


with ThreadPoolExecutor(W) as x:
    list(x.map(one, jobs))
print("DONE")
