import pandas as pd, time
from concurrent.futures import ThreadPoolExecutor
from dolt import q

days = [str(d.date()) for d in pd.date_range("2017-10-26", "2026-12-29")]
B = [days[i : i + 280] for i in range(0, len(days), 280)]


def f(b):
    s = time.time()
    r = q(
        "earnings",
        "select date,act_symbol,`rank` from rank_score where act_symbol in ('AAPL','MSFT','JPM') and date in ("
        + ",".join(f"'{d}'" for d in b)
        + ")",
        tries=4,
    )
    return r, round(time.time() - s, 1)


t = time.time()
with ThreadPoolExecutor(12) as x:
    R = list(x.map(f, B))
print("lat", [z[1] for z in R], "total", round(time.time() - t))
d = pd.DataFrame([k for r, _ in R if r for k in r["rows"]])
d.to_csv("../data/rankdates.csv", index=False)
u = pd.to_datetime(pd.Series(sorted(d.date.unique())))
print(len(u))
print(u.dt.year.value_counts().sort_index().to_dict())
print(u.dt.day_name().value_counts().to_dict())
print(u.diff().dt.days.value_counts().head(8).to_dict())
print([str(z.date()) for z in u.tail(12)])
