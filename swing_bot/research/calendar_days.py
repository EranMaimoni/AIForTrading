"""Protocol 28: does the day of the week, or the month, matter?  python -m research.calendar_days"""
import numpy as np, pandas as pd
from bot.prices import fetch
G = fetch("^GSPC", "1949-12-01", "2026-12-29")["close"].dropna(); g = 100 * G.pct_change().dropna(); g = g["1950":]
b = fetch("SPY", "1993-01-29", "2026-12-29"); S = (b["close"] * b["factor"]).dropna(); s = 100 * S.pct_change().dropna()
P = {"1950-1989": ("1950", "1989"), "1990-2009": ("1990", "2009"), "2010-2026": ("2010", "2026")}
D = ["Mon", "Tue", "Wed", "Thu", "Fri"]; M = list("JFMAMJJASOND")
def t(a, c): return (a.mean() - c.mean()) / np.sqrt(a.var() / len(a) + c.var() / len(c))
def table(key, names, scale, title):
    print(f"\n{title}: mean ({'monthly sum' if scale else 'per day'}, %) and t against the rest")
    out = {}
    for n, (x, y) in list(P.items()) + [("all", ("1950", "2026"))]:
        q = g[x:y]; k = key(q.index)
        out[n] = [f"{q[k == i].mean() * (21 if scale else 1):+.3f} ({t(q[k == i], q[k != i]):+.1f})" for i in range(len(names))]
    print(pd.DataFrame(out, index=[f"{m}{i + 1}" if scale else m for i, m in enumerate(names)]).to_string())
wd, mo = (lambda i: i.dayofweek.values), (lambda i: i.month.values - 1)
table(wd, D, False, "WEEKDAY"); table(mo, M, True, "MONTH")
for key, names, label in ((wd, D, "weekday"), (mo, M, "month")):
    a, z = g[:"2009"], g["2010":]; f = lambda q: np.array([q[key(q.index) == i].mean() for i in range(len(names))]); x, y = f(a), f(z)
    print(f"\n{label}: chosen before 2010 best {names[x.argmax()]}{x.argmax() + 1} -> rank {int((y > y[x.argmax()]).sum()) + 1} of {len(names)} later; worst {names[x.argmin()]}{x.argmin() + 1} -> rank {int((y > y[x.argmin()]).sum()) + 1}; rank correlation {pd.Series(x).corr(pd.Series(y), method='spearman'):+.2f}")
r = s["2010":]; year = lambda v: 100 * ((1 + v / 100).prod() ** (252 / len(v)) - 1); print(f"\nSPY held from 2010: {year(r):.1f}% a year")
for key, label in ((wd, "weekday"), (mo, "month")):
    pick = {y: int(pd.Series(g[:str(y - 1)].values).groupby(key(g[:str(y - 1)].index)).mean().idxmin()) for y in range(2010, 2027)}
    out = np.array([key(r.index)[i] == pick[d.year] for i, d in enumerate(r.index)]); trades = np.abs(np.diff(np.r_[0, out.astype(int)])); v = r.where(~out, 0.0)
    for cost, n in ((0, "no costs"), (0.02 + 100 * 2.5 / 50000, "costs")): print(f"  leaving on the worst {label} {sorted(set(pick.values()))}, {n}: {year(v - trades * cost):.1f}% a year, {trades.sum() / 17:.0f} orders a year; t of the difference {(lambda q: q.mean() / q.std() * len(q) ** .5)(v - trades * cost - r):+.2f}")
last = S.iloc[-1]; res = {}
for i, n in enumerate(D):
    q = S[S.index.dayofweek == i]; q = q.groupby(q.index.to_period("M")).first(); res[n] = 100 * (last / q).mean()
print("\n100$ a month since 1993, on the first such weekday of the month:", {k: f"{v * len(q):,.0f}$" for k, v in res.items()}, f"largest gap {100 * (max(res.values()) / min(res.values()) - 1):.2f}% in total")
