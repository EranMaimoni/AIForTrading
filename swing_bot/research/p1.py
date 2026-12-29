from port import *

t0 = time.time()
L = Lab()
F, S = L.F, L.S
a, b = "2018-07-01", "2025-12-31"
wkend = np.zeros(L.T, bool)
wkend[pd.Series(np.arange(L.T), index=L.dates).groupby(L.dates.to_period("W")).max().values] = True


def sc(mask, key, weekly=True):
    return np.where(mask & (wkend[:, None] if weekly else True), key, np.nan).astype(np.float64)


mom = F["mom"]
vam = mom / np.maximum(F["vol63"], 1e-3)
up = L.P["c"] > F["s200"]
b0 = dict(zip(["CAGR", "vol", "sharpe", "maxdd"], [100 * x if k != 2 else x for k, x in enumerate(ann(L.spy.loc[a:b], L.dates, L.rfs))]))
print("SPY", {k: round(v, 2) for k, v in b0.items()})
rows = []
for nm, score, kw in [
    ("mom raw, 20 slots, no stop, 60d", sc(F["U"] & up, mom), dict(slots=20, sm=0, maxd=60)),
    ("mom raw, 20, trail5", sc(F["U"] & up, mom), dict(slots=20, sm=5, tr=5, maxd=250)),
    ("mom raw, 20, stop3 tgt6", sc(F["U"] & up, mom), dict(slots=20, sm=3, tm=6, maxd=60)),
    ("mom raw, 20, stop2 tgt4", sc(F["U"] & up, mom), dict(slots=20, sm=2, tm=4, maxd=20)),
    ("mom raw, 20, trail5 + SPY>200", sc(F["U"] & up, mom), dict(slots=20, sm=5, tr=5, maxd=250, regime=L.reg)),
    ("vol-adj mom, 20, no stop, 60d", sc(F["U"] & up, vam), dict(slots=20, sm=0, maxd=60)),
    ("vol-adj mom, 20, trail5", sc(F["U"] & up, vam), dict(slots=20, sm=5, tr=5, maxd=250)),
    ("vol-adj mom, 20, trail5 + SPY>200", sc(F["U"] & up, vam), dict(slots=20, sm=5, tr=5, maxd=250, regime=L.reg)),
    ("vol-adj mom, 10, trail5 + SPY>200", sc(F["U"] & up, vam), dict(slots=10, sm=5, tr=5, maxd=250, regime=L.reg)),
    ("ATH, vam rank, trail10", sc(S["C_ath_trend"], vam, False), dict(slots=20, sm=10, tr=10, maxd=1000)),
    ("RSI2 dip, vam rank, stop3, 10d", sc(S["A_rsi2_dip"], vam, False), dict(slots=10, sm=3, maxd=10)),
    ("mom pullback, stop2 tgt3", sc(S["D_mom_pull"], vam, False), dict(slots=10, sm=2, tm=3, maxd=20)),
    ("52w breakout+vol, stop2 trail3", sc(S["B_52w_break"], vam, False), dict(slots=10, sm=2, tr=3, maxd=60)),
]:
    E, ex, tr = L.run(score, a, b, **kw)
    rows.append(dict(name=nm, **L.stat(E, ex, tr)))
R = pd.DataFrame(rows).round(2)
print(R.to_string(index=False))
print("secs", round(time.time() - t0))
