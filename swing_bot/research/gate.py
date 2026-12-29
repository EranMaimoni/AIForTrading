"""How informative is the go-live gate? Share of historical windows in which books pass it."""

from final import *

L = LabF()
F = L.F
S = L.pool("SB500")
B = L.pool("big500")
wk = streak(L)
a, z = "2018-07-02", "2026-12-28"
d = L.dates[(L.dates >= a) & (L.dates <= z)]
spyv = L.spy.loc[d].values
RND = L.many(L.score(B), a, z, n=300, mode=1, **K)[1]
SIG = L.many(L.score(S), a, z, n=300, mode=1, **K)[1]
V1 = L.many(L.score(S, wk * 1e4 - np.nan_to_num(L.dr, nan=1e4)), a, z, n=1, mode=0, **K)[1]
CALM = L.many(L.score(S, -F["vol63"]), a, z, n=1, mode=0, **K)[1]


def dd(Q):
    return (Q / np.maximum.accumulate(Q, 1) - 1).min(1)


for h, nm in ((63, "3 months"), (126, "6 months"), (252, "12 months"), (504, "24 months")):
    st = range(60, len(d) - h, 21)
    R = {k: [] for k in ("positive", "beat SPY", "gate")}
    out = {}
    for name, Q in (("random", RND), ("average SB500", SIG), ("v1.0", V1), ("calm", CALM)):
        pos = []
        bs = []
        g = []
        p80 = []
        for t in st:
            w = Q[:, t : t + h + 1]
            r = w[:, -1] / w[:, 0] - 1
            ref = RND[:, t + h] / RND[:, t] - 1
            s = spyv[t + h] / spyv[t] - 1
            q = np.quantile(ref, 0.8)
            pos.append((r > 0).mean())
            bs.append((r > s).mean())
            p80.append((r >= q).mean())
            g.append(((r > s) & (r >= q) & (dd(w) > -0.25)).mean())
        out[name] = [round(100 * np.mean(x)) for x in (pos, bs, p80, g)]
    print(nm, "windows", len(st), "| positive%, beats SPY%, top 20% of random%, passes gate% ->", out, flush=True)
