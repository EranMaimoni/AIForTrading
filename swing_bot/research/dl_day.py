"""Patient downloader: one trading day per request, all delisted names of that day packed in one JSON row. Low concurrency."""

import pandas as pd, json, os, sys, time, threading, requests
from concurrent.futures import ThreadPoolExecutor

W = int(sys.argv[1]) if len(sys.argv) > 1 else 3
OUT = "../data/deadday/"
dead = pd.read_csv("../data/dead.csv", keep_default_na=False, na_values=[""])
dead["first"] = pd.to_datetime(dead["first"], format="mixed")
dead["last"] = pd.to_datetime(dead["last"], format="mixed")
cal = pd.read_pickle("../data/index.pkl")["SPY"].index
cal = cal[(cal >= "2018-05-01") & (cal < "2026-12-29")]
loc = threading.local()
stat = {"pk": [], "scan": []}
t0 = time.time()
done = [0]
fail = [0]


def ask(sql):
    if not hasattr(loc, "s"):
        loc.s = requests.Session()
        loc.s.headers["User-Agent"] = "research-script"
    t = time.time()
    try:
        d = loc.s.get("https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/master", params={"q": sql}, timeout=62).json()
        return d.get("query_execution_status"), d.get("rows"), time.time() - t, (d.get("query_execution_message") or "")[:70]
    except Exception as e:
        return "EXC", None, time.time() - t, repr(e)[:70]


def one(ix):
    k, ds = ix
    f = OUT + ds + ".json"
    if os.path.exists(f) and (k < len(order) or json.load(open(f))["mode"] == "pk"):
        done[0] += 1
        return
    d = pd.Timestamp(ds)
    live = dead[(dead["first"] <= d) & (dead["last"] >= d)].sym.tolist()
    for a in range(40):
        ok_pk = [x for x in stat["pk"][-12:]]
        ok_sc = [x for x in stat["scan"][-12:]]
        mode = "pk"  # complete rows for every delisted name, also when it trades below $3
        wh = "act_symbol in (" + ",".join("'" + x + "'" for x in live) + ")" if mode == "pk" else "close>=3 and close*volume>=2000000"
        st, rows, sec, msg = ask(
            f"select json_arrayagg(json_array(act_symbol,open,high,low,close,volume)) x from ohlcv where date='{ds}' and {wh}"
        )
        stat[mode].append(sec if st == "Success" else 90.0)
        if st == "Success":
            x = rows[0]["x"] if rows else None
            json.dump({"mode": mode, "x": x}, open(f + ".tmp", "w"))
            os.replace(f + ".tmp", f)
            done[0] += 1
            print(ds, mode, len(x or ""), round(sec, 1), "done", done[0], "fail", fail[0], round(time.time() - t0), flush=True)
            return
        fail[0] += 1
        print(ds, mode, "FAIL", st, msg, round(sec, 1), flush=True)
        time.sleep(min(30, 3 * (a + 1)))


ser = pd.Series(cal, index=cal)
wk = ser.groupby(cal.to_period("W")).cumcount()  # 0=first session of the week
tue = [str(d.date()) for d in cal[(wk == 1).values]]
rest = (
    [str(d.date()) for d in cal[(wk == 0).values]]
    + [str(d.date()) for d in cal[(wk == 3).values]]
    + [str(d.date()) for d in cal[((wk == 2) | (wk >= 4)).values]]
)
order = tue + rest
print("days", len(order), "first pass", len(tue), flush=True)
with ThreadPoolExecutor(W) as x:
    list(x.map(one, enumerate(tue if len(sys.argv) > 2 and sys.argv[2] == "tue" else order)))
print("DONE")
