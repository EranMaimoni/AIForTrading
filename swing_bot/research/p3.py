"""Daily simulation of candidate pools with real stop/target mechanics; weekly decisions on Tuesday's close; many random books per pool."""

import sys, time
from p2 import *
from dec import *


class Lab3(Lab2):
    def __init__(s, path="../data/panel.npz"):
        Lab.__init__(s, path)
        P, F = s.P, s.F
        s.dec = decision_mask(s.dates)
        s.SB, s.used, s.mm = strong_buy(P, s.dec)
        m = np.where(F["U"], F["mdv"], np.nan)
        s.dr = np.full(m.shape, np.nan, np.float32)
        k = np.flatnonzero(s.dec)
        s.dr[k] = pd.DataFrame(m[k]).rank(axis=1, ascending=False).values
        s.up = F["U"] & (P["c"] > F["s200"])
        s.big = s.dr <= 500
        x = np.full(m.shape, np.nan, np.float32)
        x[k] = pd.DataFrame(np.where(s.big[k], F["mom"][k], np.nan)).rank(axis=1, pct=True).values
        s.bmr = x
        va = F["mom"][k] / F["vol63"][k]
        x = np.full(m.shape, np.nan, np.float32)
        x[k] = pd.DataFrame(np.where(s.big[k], va, np.nan)).rank(axis=1, pct=True).values
        s.bvr = x
        import os

        if os.path.exists("../data/hair.csv") and s.P["src"].any():
            h = pd.read_csv("../data/hair.csv", keep_default_na=False, na_values=[""])
            si = {x: j for j, x in enumerate(P["syms"])}
            for a, b in zip(h.sym, h.hair):
                if a in si:
                    s.hair[si[a]] = float(b)

    def pool(s, n):
        F = s.F
        E = {
            "universe up": lambda: s.up,
            "SB any": lambda: F["U"] & s.SB,
            "SB up": lambda: s.up & s.SB,
            "big500 up": lambda: s.big & s.up,
            "big500": lambda: s.big,
            "SB500": lambda: s.big & s.SB,
            "SB500 up": lambda: s.big & s.SB & s.up,
            "mom500 up": lambda: s.big & s.up & (s.bmr >= 0.8),
            "volmom500 up": lambda: s.big & s.up & (s.bvr >= 0.8),
            "SB300": lambda: (s.dr <= 300) & s.SB,
            "SB750": lambda: (s.dr <= 750) & s.SB,
            "mom10 up": lambda: s.up & (F["momrk"] >= 0.9),
        }[n]()
        return E & s.dec[:, None]


EXITS = {
    "none 60d": {},
    "none 120d": dict(maxd=120),
    "stop3 tgt6 60d": dict(sm=3, tm=6),
    "stop4 tgt12 60d": dict(sm=4, tm=12),
    "stop5 tr5 60d": dict(sm=5, tr=5),
    "stop5 tr5 tgt10 60d": dict(sm=5, tr=5, tm=10),
    "stop5 tr5 tgt15 120d": dict(sm=5, tr=5, tm=15, maxd=120),
    "stop6 tgt15 120d": dict(sm=6, tm=15, maxd=120),
    "stop8 tr8 120d": dict(sm=8, tr=8, maxd=120),
}


def spy(L, a, z):
    E = L.spy.loc[a:z]
    r = E.pct_change().dropna()
    y = (E.index[-1] - E.index[0]).days / 365.25
    return f"SPY CAGR {100*((E.iloc[-1]/E.iloc[0])**(1/y)-1):.1f} Sh {(r-L.rfs.reindex(r.index)).mean()/r.std()*252**.5:.2f} DD {100*(E/E.cummax()-1).min():.1f}"


if __name__ == "__main__":
    t = time.time()
    path = sys.argv[1]
    ps = sys.argv[2].split(",")
    n = int(sys.argv[3])
    slots = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    L = Lab3(path)
    print("SB rows/missing", L.mm)
    for a, z in (("2018-07-02", "2023-12-29"), ("2024-01-02", "2025-12-31"), ("2018-07-02", "2025-12-31")):
        print(f"\n=== {a}..{z}", spy(L, a, z))
        for pn in ps:
            S = L.score(L.pool(pn))
            print(pn, "| eligible/wk", round(np.isfinite(S[L.dec & (L.dates >= a) & (L.dates <= z)]).sum(1).mean()))
            for xn, k in EXITS.items():
                print(f"   {xn:22s}", line(L.many(S, a, z, n=n, slots=slots, **k)[0]), flush=True)
    print("secs", round(time.time() - t))
