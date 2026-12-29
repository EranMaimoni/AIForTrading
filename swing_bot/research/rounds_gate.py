"""Improvement tried after stage 3: trade only while it works. Also tests the plan "a few good months on paper, then real money".
  python rounds_gate.py <last year that may be used>"""
import sys
from rounds import *

last = int(sys.argv[1])
MODELS = ("S", "L1", "L3", "L10", "LU3", "N3", "A", "K")
DYNAMIC = ("W13", "W26", "W52", "W156", "R", "WU26", "RU")
SWITCH = 0.002      # cost of buying or selling the whole portfolio when the switch turns
D, D60 = Data(20), Data(60)
size_base = {b: cohorts(D, (lambda w: np.arange(D.start[w], D.start[w + 1])[D.big[D.start[w] : D.start[w + 1]]]) if b else (lambda w: np.arange(D.start[w], D.start[w + 1])), False) for b in (False, True)}
E = {}
for x in ("20", "20+", "20b", "20b+", "20n", "20n+", "20nb", "20nb+", "20nx", "20nx+"):
    for m in MODELS + (DYNAMIC if "nx" in x else ()):
        _, tag, big, plus = split(f"{m}@{x}")
        p = np.load(f"../data/rounds_pred{tag}.npz")[m]
        ranked = np.where(np.isfinite(p) & (D.big | (not big)), p, -np.inf)
        net = buffered(D, ranked)[0] if plus else cohorts(D, lambda w: (lambda r: r[np.isfinite(ranked[r])])(top(D, ranked, w)), True)
        E[f"{m}@{x}"] = net - size_base[big]
E = pd.DataFrame(E, index=D.week_date)
E = E[(E.index.year >= 1999) & (E.index.year <= 2026)]
E.to_pickle("../data/rounds_E.pkl")
E = E[E.index.year <= last]
Y = E.index.year.values


def gated(e, years=3):
    on = np.array([y == 1999 or e[(Y >= y - years) & (Y < y)].mean() > 0 for y in Y])
    return e.where(on, 0.0), pd.Series(on).groupby(Y).first()


def switched(e, weeks=52):
    """same idea, decided every week from the net excess of the last `weeks` weeks (known at that close)"""
    past = e.rolling(weeks, min_periods=26).mean().shift(1)
    on = (past > 0) | past.isna()
    return e.where(on, 0.0) - SWITCH * on.astype(int).diff().abs().fillna(0), on


stage = lambda a, b: (Y >= a) & (Y <= b)
S = {k: v for k, v in STAGES.items() if v[1] <= last}
rows = []
for v in E:
    g, on = gated(E[v])
    h, sw = switched(E[v])
    r = {"version": v, "t": nw(E[v]), "t yearly*": nw(g), "t weekly!": nw(h), "years on": int(on.sum()), "% weeks on": 100 * sw.mean()}
    for k, (a, b) in S.items():
        r[f"s{k}"], r[f"s{k}*"], r[f"s{k}!"] = (5200 * q[stage(a, b)].mean() for q in (E[v], g, h))
    rows.append(r)
t = pd.DataFrame(rows).set_index("version")
T = ["t", "t yearly*", "t weekly!"]
pd.set_option("display.width", 250)
print(f"test years 1999-{last}, net excess %/yr by stage, t over all of them. * = trades in a year only if the last 3 years were positive, ! = decided every week from the last 52")
print(t.loc[t[T].max(axis=1).sort_values(ascending=False).index[:12]].round(2).to_string())
print("\nalways trading:\n" + t.sort_values("t", ascending=False)[["t"] + [f"s{k}" for k in S]].head(12).round(2).to_string())
print("\nthe dynamic ones:\n" + t.loc[[v for v in t.index if v.split("@")[0] in DYNAMIC]].round(2).to_string())
print("\nchampion by the rule:", max((t[c].max(), t[c].idxmax() + c[-1].replace("t", "")) for c in T))

print('\nthe plan "a few good months, then real money": next 52 weeks after a good or bad start, all versions, % a year')
for weeks in (13, 26, 52):
    past, nxt = E.rolling(weeks).mean().iloc[::4], E.rolling(52).mean().shift(-52).iloc[::4]
    ok = nxt.notna() & past.notna()
    a, b = nxt.where(ok & (past > 0)).stack().dropna(), nxt.where(ok & (past <= 0)).stack().dropna()
    print(f"{weeks:3d} weeks: started well {5200 * a.mean():+.1f} (then positive in {100 * (a > 0).mean():.0f}%) | started badly {5200 * b.mean():+.1f} ({100 * (b > 0).mean():.0f}%) | started well in {100 * len(a) / (len(a) + len(b)):.0f}%")
