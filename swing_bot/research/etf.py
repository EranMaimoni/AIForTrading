"""Index-level timing rules, executed at the next open, idle cash earns T-bills, 2 bps per side."""

import pandas as pd, numpy as np

o = pd.read_pickle("../data/index.pkl")
irx = o["^IRX"].c / 100


def st(r, rf):
    e = (1 + r).cumprod()
    y = (r.index[-1] - r.index[0]).days / 365.25
    x = r - rf
    return dict(
        CAGR=100 * (e.iloc[-1] ** (1 / y) - 1),
        vol=100 * r.std() * 252**0.5,
        sharpe=x.mean() / x.std() * 252**0.5,
        maxdd=100 * (e / e.cummax() - 1).min(),
    )


def rsi(c, n):
    d = c.diff()
    u = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    w = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 * u / (u + w)


def sim(s, pos, a, b):
    d = o[s]
    k = d.adj / d.c
    O = d.o * k
    C = d.adj
    on = O / C.shift(1) - 1
    intr = C / O - 1
    p = pos.astype(float).shift(1).fillna(0)
    pp = p.shift(1).fillna(0)  # p: held after today's open
    rf = (irx.reindex(C.index).ffill() / 252).fillna(0)
    r = (1 + pp * on) * (1 + p * intr) - 1 + (1 - p) * rf - (p - pp).abs() * 0.0002
    r = r.loc[a:b]
    return dict(**st(r, rf.loc[a:b]), expo=100 * p.loc[a:b].mean(), trades=int(((p - pp) > 0).loc[a:b].sum()))


rows = []
for s in ["SPY", "QQQ"]:
    c = o[s].adj
    m200 = c.rolling(200).mean()
    m5 = c.rolling(5).mean()
    r2 = rsi(c, 2)
    P = {"buy & hold": pd.Series(True, index=c.index), "above 200d MA": c > m200}
    z = []
    h = False
    for t in range(len(c)):
        if not h and c.iloc[t] > m200.iloc[t] and r2.iloc[t] < 10:
            h = True
        elif h and c.iloc[t] > m5.iloc[t]:
            h = False
        z.append(h)
    P["RSI2<10 dip above 200d"] = pd.Series(z, index=c.index)
    P["200d OR dip combo"] = P["above 200d MA"] | (r2 < 5)
    P["12m abs momentum (monthly)"] = (
        (c / c.shift(252) - 1 > 0).groupby(c.index.to_period("M")).transform("last").shift(21).fillna(False).astype(bool)
    )
    for a, b in [("2006-01-01", "2017-12-31"), ("2018-01-01", "2025-12-31"), ("2026-01-01", "2026-12-28")]:
        for n, p in P.items():
            rows.append(dict(etf=s, rule=n, per=a[:4] + "-" + b[:4], **sim(s, p, a, b)))
print(pd.DataFrame(rows).round(2).to_string(index=False))
