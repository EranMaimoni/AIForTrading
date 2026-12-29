import pandas as pd, sys, string, time
from concurrent.futures import ThreadPoolExecutor
from dolt import q

# split the key space so that pages can be fetched in parallel
keys = [""] + [a for a in string.ascii_uppercase] + ["ZZZZZZZ"]
fine = []
for a in string.ascii_uppercase:
    fine += [a, a + "F", a + "L", a + "R"]
b = [""] + fine + ["~"]


def get(i):
    lo, hi = b[i], b[i + 1]
    r = q(
        "stocks",
        f"select act_symbol, security_name, listing_exchange, is_etf, is_test_issue, financial_status, last_seen from symbol where act_symbol >= '{lo}' and act_symbol < '{hi}'",
        tries=4,
    )
    return (lo, hi, r)


t = time.time()
with ThreadPoolExecutor(6) as x:
    res = list(x.map(get, range(len(b) - 1)))
bad = [(l, h) for l, h, r in res if r is None or r["status"] != "Success"]
print("bad", bad, "secs", round(time.time() - t))
df = pd.DataFrame([k for l, h, r in res if r for k in r["rows"]]).drop_duplicates("act_symbol")
df.to_csv("../data/symbols.csv", index=False)
print(len(df))
print(df.is_etf.value_counts(dropna=False).to_dict())
df["last_seen"] = pd.to_datetime(df.last_seen)
print(df.last_seen.dt.to_period("Q").value_counts().sort_index().to_string())
