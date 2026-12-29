import sys, time
from load import *
from engine import *

IDX = pd.read_pickle("../data/index.pkl")


def ann(eq, dates, rf):
    r = eq.pct_change().dropna()
    y = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / y) - 1
    vol = r.std() * np.sqrt(252)
    ex = r - rf.reindex(r.index).fillna(0)
    sh = ex.mean() / ex.std() * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    return cagr, vol, sh, dd


class Lab:
    def __init__(s, path="../data/panel.npz"):
        s.P = load(path)
        s.F = features(s.P)
        s.S = signals(s.P, s.F)
        P = s.P
        s.dates = P["dates"]
        s.T, s.N = P["valid"].shape
        s.norule = np.zeros((s.T, s.N), bool)
        s.C = np.nan_to_num(P["c"])
        s.hair = np.zeros(s.N)
        irx = IDX["^IRX"].c.reindex(s.dates).ffill().values / 100
        gap = np.r_[1, np.diff(s.dates.values).astype("timedelta64[D]").astype(int)]
        s.rf = np.nan_to_num(irx) * gap / 365
        s.rfs = pd.Series(s.rf, index=s.dates)
        spy = IDX["SPY"].adj.reindex(s.dates)
        s.spy = spy
        s.reg = (spy > spy.rolling(200).mean()).values
        s.on = np.ones(s.T, bool)

    def run(
        s,
        score,
        a,
        b,
        slots=10,
        sm=3.0,
        tm=0.0,
        tr=0.0,
        maxd=60,
        riskf=0.0,
        wmax=0.1,
        maxnew=99,
        rule=None,
        regime=None,
        cm=1.0,
        comm=0.0,
        eq0=1e5,
    ):
        t0 = s.dates.searchsorted(pd.Timestamp(a))
        t1 = s.dates.searchsorted(pd.Timestamp(b), side="right")
        F, P = s.F, s.P
        eq, ex, i, e, x, r, w, v = sim_port(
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
            s.rf,
            comm,
            float(eq0),
            s.on if regime is None else regime,
        )
        E = pd.Series(eq, index=s.dates[t0:t1])
        return E, ex, pd.DataFrame(dict(i=i, e=e, x=x, r=r, w=w, v=v))

    def stat(s, E, ex, tr):
        c, v, sh, dd = ann(E, s.dates, s.rfs)
        b = s.spy.loc[E.index[0] : E.index[-1]]
        q = pd.concat([E.pct_change(), b.pct_change()], axis=1).dropna()
        beta = q.cov().iloc[0, 1] / q.iloc[:, 1].var()
        rf = s.rfs.reindex(q.index)
        al = (q.iloc[:, 0] - rf) - beta * (q.iloc[:, 1] - rf)
        return dict(
            CAGR=100 * c,
            vol=100 * v,
            sharpe=sh,
            maxdd=100 * dd,
            beta=beta,
            alpha=100 * 252 * al.mean(),
            t_a=al.mean() / al.std() * np.sqrt(len(al)),
            expo=100 * ex.mean(),
            ntr=len(tr),
            win=100 * (tr.r > 0).mean(),
            avg=100 * tr.r.mean(),
            hold=(tr.x - tr.e).mean(),
        )
