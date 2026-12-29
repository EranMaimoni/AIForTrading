import pandas as pd, numpy as np

I = pd.read_pickle("../data/index.pkl")
irx = I["^IRX"].c / 100


def st(s, a, b):
    x = I[s].adj.loc[a:b]
    r = x.pct_change().dropna()
    y = (x.index[-1] - x.index[0]).days / 365.25
    rf = irx.reindex(r.index).ffill() / 252
    return f"{100*((x.iloc[-1]/x.iloc[0])**(1/y)-1):6.1f}% Sh {(r-rf).mean()/r.std()*252**.5:5.2f} DD {100*(x/x.cummax()-1).min():6.1f}%"


for a, b in [("2015-10-13", "2025-12-31"), ("2018-07-02", "2025-12-31"), ("2026-01-02", "2026-12-28"), ("2015-10-13", "2026-12-28")]:
    print(a, b)
    [print("  ", s, st(s, a, b)) for s in ("SPY", "QQQ", "RSP", "MDY", "IWM", "MTUM", "SPMO")]
