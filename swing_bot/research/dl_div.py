import pandas as pd, json, time, requests

S = requests.Session()
S.headers["User-Agent"] = "research-script"
s = sorted(pd.read_parquet("../data/target.parquet").sym.unique())
out = []
bad = 0
for a in range(0, len(s), 45):
    b = s[a : a + 45]
    sql = (
        "select json_arrayagg(json_array(act_symbol,ex_date,amount)) x from dividend where act_symbol in ("
        + ",".join("'" + x + "'" for x in b)
        + ") and ex_date>='2018-04-01'"
    )
    for k in range(12):
        t = time.time()
        try:
            d = S.get("https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/master", params={"q": sql}, timeout=62).json()
            st = d.get("query_execution_status")
        except Exception as e:
            st = repr(e)[:50]
        print(a, st, round(time.time() - t, 1), flush=True)
        if st == "Success":
            x = d["rows"][0]["x"]
            out += json.loads(x) if x else []
            break
        time.sleep(4)
    else:
        bad += 1
pd.DataFrame(out, columns=["sym", "ex_date", "amount"]).to_csv("../data/all_dividends.csv", index=False)
print("DONE", len(out), "bad", bad)
