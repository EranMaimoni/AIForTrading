"""The frozen v1.0 rules, exactly as in config.json, on any period. $10,000, $1 per order, tiered spread cost, no interest on idle cash."""

import sys, json
from full import *

CFG = json.load(open(Path(__file__).resolve().parents[1] / "config.json"))
RU = CFG["rules"]
K = dict(
    sm=RU["stop_atr"],
    tm=RU["target_atr"],
    tr=RU["trail_atr"],
    maxd=RU["max_sessions"],
    slots=RU["slots"],
    comm=CFG["costs"]["commission"],
    eq0=CFG["capital"],
    rfon=0.0,
)


def streak(L, cap=8):
    wk = np.zeros((L.T, L.N), np.float32)
    prev = np.zeros(L.N)
    for j in np.flatnonzero(L.dec):
        prev = np.where(L.SB[j], prev + 1, 0)
        wk[j] = np.minimum(prev, cap)
    return wk


def runall(L, a, z, n=200):
    wk = streak(L)
    E = L.pool("SB500")
    key = wk * 1e4 - np.nan_to_num(L.dr, nan=1e4)
    out = {}
    out["main"] = L.many(L.score(E, key), a, z, n=1, mode=0, **K)
    out["signal"] = L.many(L.score(E), a, z, n=n, mode=1, **K)
    out["random"] = L.many(L.score(L.pool("big500")), a, z, n=n, mode=1, **K)
    va = L.F["mom"] / L.F["vol63"]
    out["momentum"] = L.many(L.score(L.pool("volmom500 up"), va), a, z, n=1, mode=0, **K)
    return out


def show(L, a, z, n=200):
    o = runall(L, a, z, n)
    E = L.spy.loc[a:z]
    tot = lambda m: 100 * (m[1][:, -1] / K["eq0"] - 1)
    s = 100 * (E.iloc[-1] / E.iloc[0] - 1)
    print(f"\n=== {a} .. {z}   SPY total {s:.1f}%  |", spy(L, a, z))
    r = tot(o["random"])
    for k, m in o.items():
        q = tot(m)
        print(f"{k:9s} total {q.mean():7.1f}% [{np.percentile(q,5):6.1f},{np.percentile(q,95):6.1f}]  {line(m[0])}")
    print(
        "main beats",
        round(100 * (tot(o["main"])[0] > r).mean()),
        "% of random books; signal average beats",
        round(100 * (tot(o["signal"]).mean() > r).mean()),
        "%; beats SPY: signal books",
        round(100 * (tot(o["signal"]) > s).mean()),
        "% random books",
        round(100 * (r > s).mean()),
        "%",
    )
    return o


if __name__ == "__main__":
    t = time.time()
    L = LabF(with_dead=(len(sys.argv) < 2 or sys.argv[1] != "surv"))
    print("SB rows/missing", L.mm)
    for a, z in (("2018-07-02", "2023-12-29"), ("2024-01-02", "2025-12-31"), ("2018-07-02", "2025-12-31")):
        show(L, a, z)
    print("secs", round(time.time() - t))
