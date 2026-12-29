import pandas as pd, json, time, requests, sys

S = requests.Session()
S.headers["User-Agent"] = "research-script"


def ask(sql, tries=25):
    for a in range(tries):
        t = time.time()
        try:
            d = S.get("https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/master", params={"q": sql}, timeout=62).json()
            if d.get("query_execution_status") == "Success":
                return d["rows"]
            print(
                "fail",
                d.get("query_execution_status"),
                (d.get("query_execution_message") or "")[:90],
                round(time.time() - t, 1),
                flush=True,
            )
        except Exception as e:
            print("exc", repr(e)[:80], round(time.time() - t, 1), flush=True)
        time.sleep(3 + 2 * a)
    return None


print(ask("select * from split limit 2"), ask("select * from dividend limit 2"), flush=True)
r = ask("select json_arrayagg(json_array(act_symbol,ex_date,to_factor,for_factor)) x from split where ex_date>='2018-04-01'")
if r:
    x = json.loads(r[0]["x"])
    pd.DataFrame(x, columns=["sym", "ex_date", "to_factor", "for_factor"]).to_csv("../data/all_splits.csv", index=False)
    print("splits", len(x), flush=True)
import string

out = []
C = [
    "",
    "AF",
    "AU",
    "BI",
    "CB",
    "CL",
    "CS",
    "DI",
    "EG",
    "EX",
    "FN",
    "GE",
    "GR",
    "HO",
    "IN",
    "JP",
    "KR",
    "LO",
    "MC",
    "MO",
    "NI",
    "OG",
    "PD",
    "PN",
    "RA",
    "RO",
    "SF",
    "SP",
    "TB",
    "TR",
    "UN",
    "VI",
    "WB",
    "XO",
    "~",
]
for lo, hi in zip(C[:-1], C[1:]):
    r = ask(
        f"select json_arrayagg(json_array(act_symbol,ex_date,amount)) x from dividend where act_symbol>='{lo}' and act_symbol<'{hi}' and ex_date>='2018-04-01'"
    )
    if r is None:
        print("LOST", lo, hi, flush=True)
        continue
    x = json.loads(r[0]["x"]) if r[0]["x"] else []
    out += x
    print(lo, hi, len(x), flush=True)
pd.DataFrame(out, columns=["sym", "ex_date", "amount"]).to_csv("../data/all_dividends.csv", index=False)
print("DONE", len(out))
