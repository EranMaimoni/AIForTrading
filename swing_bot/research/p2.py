"""Random books drawn from each candidate pool, identical exits. Measures the pool (signal) and the exits separately from luck of the draw."""

import sys, time
from port import *
from engine2 import *
from zk import ladder


class Lab2(Lab):
    def __init__(s, path="../data/panel.npz", lag=1):
        super().__init__(path)
        r = ladder("../data/rank1.parquet", s.P, lag)
        s.snap = r
        s.dec = np.zeros(s.T, bool)
        s.dec[r.t.unique()] = True
        s.SB = np.zeros((s.T, s.N), bool)
        s.SB[r.t.values, r.i.values] = True
        s.up = s.F["U"] & (s.P["c"] > s.F["s200"])
        hf = "../data/hair.csv"
        import os

        if os.path.exists(hf):
            h = pd.read_csv(hf, keep_default_na=False, na_values=[""])
            si = {x: k for k, x in enumerate(s.P["syms"])}
            for a, b in zip(h.sym, h.hair):
                if a in si:
                    s.hair[si[a]] = b

    def pool(s, name):
        E = {
            "universe up": s.up,
            "SB up": s.up & s.SB,
            "SB any": s.F["U"] & s.SB,
            "mom10 up": s.up & (s.F["momrk"] >= 0.9),
            "SB up mom50": s.up & s.SB & (s.F["momrk"] >= 0.5),
            "SB up mom70": s.up & s.SB & (s.F["momrk"] >= 0.7),
            "universe": s.F["U"],
        }[name]
        return E & s.dec[:, None]

    def many(
        s,
        score,
        a,
        b,
        n=200,
        mode=1,
        slots=20,
        sm=0.0,
        tm=0.0,
        tr=0.0,
        maxd=60,
        riskf=0.0,
        wmax=0.1,
        maxnew=99,
        rule=None,
        cm=1.0,
        comm=0.0,
        eq0=1e5,
        rfon=1.0,
        dec=None,
    ):
        t0 = s.dates.searchsorted(pd.Timestamp(a))
        t1 = s.dates.searchsorted(pd.Timestamp(b), side="right")
        F, P = s.F, s.P
        Q, X, TI, TE, TX, TR, TW, NN = books(
            P["o"],
            P["h"],
            P["l"],
            s.C,
            F["atr"],
            P["valid"],
            s.norule if rule is None else rule,
            s.hair,
            (F["cost"] * cm).astype(np.float32),
            score,
            s.dec if dec is None else dec,
            t0,
            t1,
            slots,
            float(sm),
            float(tm),
            float(tr),
            int(maxd),
            riskf,
            wmax,
            maxnew,
            s.rf * rfon,
            comm,
            float(eq0),
            mode,
            np.arange(n) + 1,
            4000,
        )
        d = s.dates[t0:t1]
        y = (d[-1] - d[0]).days / 365.25
        cg = (Q[:, -1] / Q[:, 0]) ** (1 / y) - 1
        R = Q[:, 1:] / Q[:, :-1] - 1
        ex = R - s.rf[t0 + 1 : t1]
        sh = ex.mean(1) / ex.std(1) * np.sqrt(252)
        dd = (Q / np.maximum.accumulate(Q, 1) - 1).min(1)
        done = TW > 0
        tr_ = np.where(done, TR, np.nan)
        hold = np.where(done, TX - TE, np.nan)
        return (
            dict(
                cagr=cg,
                sharpe=sh,
                dd=dd,
                ntr=NN,
                avg=np.nanmean(tr_, 1),
                win=np.nanmean(np.where(done, TR > 0, np.nan), 1),
                hold=np.nanmean(hold, 1),
                expo=X.mean(1),
            ),
            Q,
            (TI, TE, TX, TR, TW, NN),
        )

    def score(s, E, key=None):
        x = np.random.default_rng(0).random((s.T, s.N)) if key is None else key
        return np.where(E, x, np.nan).astype(np.float32)


def line(m):
    q = lambda x, p: np.percentile(x, p)
    return f"CAGR {100*m['cagr'].mean():6.1f} [{100*q(m['cagr'],5):5.1f},{100*q(m['cagr'],95):5.1f}]  Sh {m['sharpe'].mean():5.2f} [{q(m['sharpe'],5):5.2f},{q(m['sharpe'],95):5.2f}]  DD {100*m['dd'].mean():6.1f}  tr/y {m['ntr'].mean():5.0f}  avg {100*m['avg'].mean():5.2f}%  win {100*m['win'].mean():3.0f}%  hold {m['hold'].mean():3.0f}  expo {100*m['expo'].mean():3.0f}"


if __name__ == "__main__":
    t = time.time()
    L = Lab2(sys.argv[1] if len(sys.argv) > 1 else "../data/panel.npz")
    print("loaded", round(time.time() - t))
    X = {
        "no stop 60d": {},
        "stop3 tgt6": dict(sm=3, tm=6),
        "stop3 trail5": dict(sm=3, tr=5),
        "stop5 trail5": dict(sm=5, tr=5),
        "stop5 tr5 tgt10": dict(sm=5, tr=5, tm=10),
        "stop4 tgt12": dict(sm=4, tm=12),
    }
    W = [("2018-07-02", "2023-12-29"), ("2024-01-02", "2025-12-31")]
    b = L.spy
    for a, z in W:
        E = b.loc[a:z]
        r = E.pct_change().dropna()
        y = (E.index[-1] - E.index[0]).days / 365.25
        print(
            f"\n=== {a} .. {z}  SPY CAGR {100*((E.iloc[-1]/E.iloc[0])**(1/y)-1):.1f} Sh {(r-L.rfs.reindex(r.index)).mean()/r.std()*252**.5:.2f} DD {100*(E/E.cummax()-1).min():.1f}"
        )
        for pn in ["universe up", "SB up", "SB any", "mom10 up", "SB up mom50"]:
            S = L.score(L.pool(pn))
            print(pn, "| eligible per week", round(np.isfinite(S[L.dec]).sum(1).mean()))
            for xn, k in X.items():
                print(f"   {xn:16s}", line(L.many(S, a, z, n=100, **k)[0]), flush=True)
    print("secs", round(time.time() - t))
