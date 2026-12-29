"""Tiny cached client for the public DoltHub SQL API."""

import hashlib, json, os, time, requests

CACHE = "../data/dolt"
S = requests.Session()
S.headers["User-Agent"] = "research-script"


def q(db, sql, tries=6, timeout=70, quiet=False):
    f = os.path.join(CACHE, hashlib.md5((db + sql).encode()).hexdigest() + ".json")
    if os.path.exists(f):
        return json.load(open(f))
    err = ""
    for i in range(tries):
        try:
            r = S.get(f"https://www.dolthub.com/api/v1alpha1/post-no-preference/{db}/master", params={"q": sql}, timeout=timeout)
            d = r.json()
            st = d.get("query_execution_status")
            if st in ("Success", "RowLimit"):
                out = {"status": st, "rows": d["rows"]}
                tmp = f + f".{os.getpid()}.{time.time_ns()}.tmp"
                json.dump(out, open(tmp, "w"))
                os.replace(tmp, f)
                return out
            err = f"{st} {d.get('query_execution_message','')[:120]}"
        except Exception as e:
            err = repr(e)[:160]
        time.sleep(2 * (i + 1))
    if not quiet:
        print("FAILED", err, sql[:120], flush=True)
    return None
