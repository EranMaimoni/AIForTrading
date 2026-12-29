"""All final numbers for the report, on the full panel (delisted names included). Part = argv[1]."""

import sys
from final import *
from wk import nw

t = time.time()
w = sys.argv[1]
L = LabF()
F = L.F
S = L.pool("SB500")
B = L.pool("big500")
wk = streak(L)
KM = wk * 1e4 - np.nan_to_num(L.dr, nan=1e4)
KC = -F["vol63"]
A0, Z0 = "2018-07-02", "2026-12-28"


def one(name, E, key=None, per=((A0, "2025-12-31"), ("2026-01-02", Z0), (A0, Z0)), n=200, **kw):
    k = {**K, **kw}
    out = []
    for a, z in per:
        m, Q, _ = L.many(L.score(E, key), a, z, n=1 if key is not None else n, mode=0 if key is not None else 1, **k)
        out.append(f"{100*m['cagr'].mean():6.1f}% Sh{m['sharpe'].mean():5.2f} DD{100*m['dd'].mean():5.0f}%")
    print(
        f"{name:36s}",
        " | ".join(out),
        f"| trades {m['ntr'].mean():.0f} win {100*m['win'].mean():.0f}% avg {100*m['avg'].mean():.2f}% hold {m['hold'].mean():.0f}",
        flush=True,
    )


if w == "main":
    print("SB rows/missing", L.mm, "delisted in panel", int(L.P["src"].sum()))
    [print(a, z, spy(L, a, z)) for a, z in ((A0, "2025-12-31"), ("2026-01-02", Z0), (A0, Z0))]
    one("main v1.0", S, KM)
    one("calm", S, KC)
    one("average SB500 book", S)
    one("average random-500 book", B)
if w == "exits":
    for n, k in (
        ("no stop, no target", dict(sm=0.0, tm=0.0, tr=0.0)),
        ("stop 2 / target 4", dict(sm=2.0, tm=4.0, tr=0.0)),
        ("stop 3 / target 6", dict(sm=3.0, tm=6.0, tr=0.0)),
        ("stop 5 trail 5 / target 10 (bot)", {}),
        ("stop 8 only", dict(sm=8.0, tm=0.0, tr=0.0)),
    ):
        one("random-500: " + n, B, per=((A0, Z0),), n=150, **k)
        one("SB500: " + n, S, per=((A0, Z0),), n=150, **k)
if w == "tax":
    d = L.dates[(L.dates >= A0) & (L.dates <= Z0)]
    sp = L.spy.loc[d].pct_change().dropna()
    rf = L.rfs.reindex(sp.index)
    ny = (d[-1] - d[0]).days / 365.25

    def tax(y):
        v = 1.0
        c = 0.0
        for r in y:
            g = v * r
            x = 0.25 * max(0, g - c)
            c = max(0, c - g)
            v += g - x
        return v

    C = {}

    def rep(name, E, key=None):
        m, Q, _ = L.many(L.score(E, key), A0, Z0, n=1 if key is not None else 200, mode=0 if key is not None else 1, **K)
        al = []
        ats = []
        be = []
        for q in Q[:60]:
            r = pd.Series(q, index=d).pct_change().dropna()
            b = np.cov(r, sp)[0, 1] / sp.var()
            x = (r - rf) - b * (sp - rf)
            al.append((100 * 252 * x.mean(), nw(x, 10)))
            be.append(b)
            ats.append(tax(((1 + r).groupby(r.index.year).prod() - 1).values) ** (1 / ny) - 1)
        M = pd.Series(Q.mean(0), index=d)
        C[name] = M
        yr = (M.pct_change().dropna() + 1).groupby(d[1:].year).prod() - 1
        print(
            f"{name:24s} beta {np.mean(be):.2f} alpha {np.mean([a for a,_ in al]):.1f}% t {np.mean([b for _,b in al]):.1f} CAGR {100*np.mean((Q[:,-1]/Q[:,0])**(1/ny)-1):.1f}% after-tax {100*np.mean(ats):.1f}% |",
            " ".join(f"{y}:{100*x:.0f}" for y, x in yr.items()),
            flush=True,
        )

    rep("main", S, KM)
    rep("calm", S, KC)
    rep("signal", S)
    rep("random", B)
    C["SPY"] = 10000 * L.spy.loc[d] / L.spy.loc[d[0]]
    pd.DataFrame(C).to_csv("../data/curves.csv")
if w == "cost":
    for eq, cm in ((2000, 1.0), (5000, 1.0), (10000, 1.0), (25000, 1.0), (10000, 0.35), (10000, 7.5)):
        one(f"SB500 ${eq}, ${cm}/order", S, per=((A0, Z0),), n=120, comm=cm, eq0=float(eq))
print("secs", round(time.time() - t))
