"""The rounds of PROTOCOL.md.
  python rounds.py fit 20                 fit every contestant for every test year (prints nothing about results)
  python rounds.py show 20 20,20+ 1 [2..] results of the given stages only, for the versions listed
Versions: horizon in sessions (20 as pre-registered, 60 tried after stage 1), "+" rank buffer (after stage 1),
"n" common noise removed and "b" 500 biggest stocks only (after stage 2), "x" three more signals (after stage 3).
"""
import sys, time, warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from engine2 import books
from rounds_data import SIGNALS, ranks

warnings.filterwarnings("ignore")
STAGES = {1: (1999, 2005), 2: (2006, 2012), 3: (2013, 2019), 4: (2020, 2026)}
NAMES = SIGNALS + ["strong_buy"]
PICKS, KEEP, RIDGE = 50, 200, 0.01
TREND = ("mom", "resmom", "high52", "news", "day_mom")
GBM = dict(n_estimators=250, learning_rate=0.03, num_leaves=31, min_child_samples=2000, subsample=0.5, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10, n_jobs=4, verbose=-1, random_state=0)
STACK = GBM | dict(n_estimators=150, num_leaves=8, colsample_bytree=0.8)


class Data:
    def __init__(s, horizon=20, neutral=False, more=False, path="../data/rounds.npz"):
        z = np.load(path, allow_pickle=True)
        s.horizon, s.hold, tag = horizon, horizon // 5, "" if horizon == 20 else str(horizon)
        s.w, s.i, s.y, s.has_y, s.up, s.cost = (z[k] for k in ("w", "i", "y" + tag, "has_y" + tag, "up", "cost"))
        s.rows, s.dates = z["rows"], pd.DatetimeIndex(z["dates"])
        s.week_date = s.dates[s.rows]
        s.first, s.week = np.clip(z["first"], -1, 3), np.clip(z["week"], -1, 3)
        s.spy, s.W, s.N = z["spy"], len(s.rows), z["first"].shape[1]
        s.X = np.column_stack([z["X"], s.strong_buy()]).astype(np.float32)
        s.start = np.searchsorted(s.w, np.arange(s.W + 1))      # rows of week w: start[w]:start[w+1]
        s.big = pd.Series(z["mdv"]).groupby(s.w).rank(ascending=False).values <= 500
        s.tag, s.names = f"{horizon}{'n' if neutral else ''}{'x' if more else ''}", NAMES
        if neutral:                                             # see rounds_neutral.py
            q = np.load("../data/rounds_neutral.npz")
            s.X, s.y = q["X"], q[f"y{horizon}"]
        if more:                                                # see rounds_more.py
            q = np.load("../data/rounds_more.npz")
            s.X, s.y, s.names = q["X"], q["y20"], list(q["names"])
        s.year = s.week_date.year.values
        q = pd.Series(s.spy)
        s.state = np.column_stack([(q / q.rolling(200).mean() - 1).values[s.rows], (np.log(q).diff().rolling(63).std() * 252**0.5).values[s.rows]])

    def strong_buy(s):
        from dec import strong_buy
        p = np.load("../data/panel95.npz", allow_pickle=True)
        dec = np.zeros(len(s.dates), bool)
        dec[s.rows] = True
        sb, used, _ = strong_buy(dict(syms=p["syms"], valid=p["valid"], dates=s.dates), dec)
        have = np.isin(s.rows, list(used))
        x = np.full((s.W, s.N), np.nan)
        x[s.w, s.i] = sb[s.rows[s.w], s.i]
        r = ranks(x)
        r[~have] = 0
        return r[s.w, s.i]

    def train_weeks(s, year, years):
        """weeks whose outcome was complete before the first session of `year`"""
        first = np.searchsorted(s.dates, pd.Timestamp(year, 1, 1))
        return np.flatnonzero((s.year >= year - years) & (s.rows + s.horizon < first))

    def mask(s, weeks):
        m = np.zeros(s.W, bool)
        m[weeks] = True
        return m[s.w]


def linear(XX, Xy, n, weeks, use, signed=True):
    a = XX[weeks][:, use][:, :, use].sum(0) / n[weeks].sum() + RIDGE * np.eye(len(use))
    c = Xy[weeks][:, use].sum(0) / n[weeks].sum()
    b = np.zeros(XX.shape[1])
    if signed:
        l = cholesky(a, lower=True)
        b[use] = nnls(l.T, solve_triangular(l, c, lower=True))[0]
    else:
        b[use] = np.linalg.solve(a, c)
    return b


def cs_rank(D, p):
    """rank of a long prediction vector inside each week"""
    return (pd.Series(p).groupby(D.w).rank(pct=True) - 0.5).values.astype(np.float32)


def fit(D):
    ok, K = D.has_y, len(D.names)
    trend = [k for k, x in enumerate(D.names) if x in TREND]
    other = [k for k in range(K) if k not in trend]
    XX, Xy, n = np.zeros((D.W, K, K)), np.zeros((D.W, K)), np.zeros(D.W)
    for w in range(D.W):
        r = slice(D.start[w], D.start[w + 1])
        x, y = D.X[r][ok[r]].astype(float), D.y[r][ok[r]].astype(float)
        XX[w], Xy[w], n[w] = x.T @ x, x.T @ y, len(x)
    P = {k: np.full(len(D.w), np.nan, np.float32) for k in ("L1", "L3", "L10", "T3", "V3", "LU3", "N3", "K")}
    weights = {}
    everything = list(range(K))
    for Y in range(1997, 2027):
        te = D.year[D.w] == Y
        for name, years, use, signed in (("L1", 1, everything, True), ("L3", 3, everything, True), ("L10", 10, everything, True), ("T3", 3, trend, True), ("V3", 3, other, True), ("LU3", 3, everything, False)):
            b = linear(XX, Xy, n, D.train_weeks(Y, years), use, signed)
            weights[name, Y] = b
            P[name][te] = D.X[te] @ b
        if Y >= 1999:
            tr = D.mask(D.train_weeks(Y, 3)) & ok
            P["N3"][te] = lgb.LGBMRegressor(**GBM).fit(D.X[tr], D.y[tr]).predict(D.X[te])
    base = np.column_stack([cs_rank(D, P[k]) for k in ("L1", "L3", "L10", "T3", "V3")])
    P["A"] = np.nanmean(base, axis=1).astype(np.float32)
    Z = np.column_stack([base, D.state[D.w]])
    seen = np.isfinite(base).all(1)
    for Y in range(1999, 2027):
        te, tr = D.year[D.w] == Y, D.mask(D.train_weeks(Y, 3)) & ok & seen
        P["K"][te] = lgb.LGBMRegressor(**STACK).fit(Z[tr], D.y[tr]).predict(Z[te])
    P["S"] = D.X.sum(1)
    P["C"] = np.random.default_rng(1).random(len(D.w)).astype(np.float32)
    np.savez(f"../data/rounds_pred{D.tag}.npz", **P)
    pd.DataFrame({f"{k}|{y}": b for (k, y), b in weights.items()}, index=D.names).to_csv(f"../data/rounds_weights{D.tag}.csv")


def nw(x, lag=12):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    e, n = x - x.mean(), len(x)
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n)


def top(D, p, w, k=PICKS):
    r = np.arange(D.start[w], D.start[w + 1])
    return r[np.argsort(-p[r], kind="stable")[:k]]


def cohorts(D, choose, net):
    """weekly return of overlapping weekly cohorts, each held for the horizon; `choose(w)` gives the rows bought at week w"""
    HOLD = D.hold
    ret, live = np.zeros(D.W), np.zeros(D.W)
    for w in range(D.W - 1):
        r = choose(w)
        if r is None or not len(r):
            continue
        i, c = D.i[r], D.cost[r].mean() if net else 0.0
        for k in range(HOLD):
            if w + k >= D.W - 1:
                break
            x = np.nanmean((D.first if k == 0 else D.week)[w + k][i])
            ret[w + k] += x - (c if k in (0, HOLD - 1) else 0)
            live[w + k] += 1
    return np.where(live == HOLD, ret / np.maximum(live, 1), np.nan)


def buffered(D, p, k=PICKS, keep=KEEP):
    """weekly return of a 50-stock portfolio that sells a stock only after it left the `keep` best of the model"""
    ret, bought = np.full(D.W, np.nan), np.zeros(D.W)
    held, cost = np.zeros(0, int), np.full(D.N, 0.0025)
    for w in range(D.W - 1):
        r = np.arange(D.start[w], D.start[w + 1])
        if not np.isfinite(p[r]).any():
            continue
        order = D.i[top(D, p, w, keep)]
        cost[D.i[r]] = D.cost[r]
        stay = held[np.isin(held, order)]
        sold = held[~np.isin(held, order)]
        new = order[~np.isin(order, stay)][: k - len(stay)]
        x = np.concatenate([D.week[w][stay], D.first[w][new]])
        ret[w] = np.nanmean(x) - (cost[sold].sum() + cost[new].sum()) / k
        bought[w] = len(new) / k
        held = np.concatenate([stay, new])
    return ret, bought


def wide(D, P, names):
    """net excess return of the 50 best over the average stock of the universe, week by week.
    A name ending in "+" is the same model with the rank buffer instead of a fixed holding time."""
    base = cohorts(D, lambda w: np.arange(D.start[w], D.start[w + 1]), False)
    out = {}
    for k in names:
        p = P[k.rstrip("+")]
        if k.endswith("+"):
            out[k] = buffered(D, p)[0] - base
        else:
            out[k] = cohorts(D, lambda w: top(D, p, w) if np.isfinite(p[D.start[w] : D.start[w + 1]]).any() else None, True) - base
    return pd.DataFrame(out, index=D.week_date), base


def ic(D, p):
    d = pd.DataFrame({"w": D.w, "p": cs_rank(D, p), "y": np.where(D.has_y, D.y, np.nan)}).dropna()
    d["py"], d["pp"], d["yy"] = d.p * d.y, d.p**2, d.y**2
    g = d.groupby("w")[["py", "pp", "yy"]].sum()
    return (g.py / np.sqrt(g.pp * g.yy)).reindex(range(D.W)).values


class Bot:
    """the bot's own mechanics on one test year at a time, starting with an empty $10,000 book"""

    def __init__(s, D):
        p = np.load("../data/panel95.npz", allow_pickle=True)
        s.D = D
        s.V, s.O, s.H, s.L, s.C = (p[k] for k in ("valid", "o", "h", "l", "c"))
        s.A = np.load("../data/rounds.npz", allow_pickle=True)["atr"]
        s.V = s.V.copy()
        s.V[(D.dates.year == 2005), int(np.flatnonzero(p["syms"] == "TDS")[0])] = False      # a 40x bad tick
        s.dec = np.zeros(len(D.dates), bool)
        s.dec[D.rows] = True

    def run(s, eligible, a, b, n=100, seed=0, sm=5.0, tm=10.0, tr=5.0, maxd=60, slots=15, comm=1.0, keep=None):
        """`eligible(w)` -> rows of the long table that may be bought; books pick from them at random.
        `keep(w)` -> rows that may stay; with it a stock is sold when it leaves that list, not after a fixed time"""
        D = s.D
        t0, t1 = np.searchsorted(D.dates, pd.Timestamp(a)), np.searchsorted(D.dates, pd.Timestamp(b), side="right")
        T = t1 - t0
        score, cost, rule = np.full((T, D.N), np.nan), np.full((T, D.N), 0.0025, np.float32), np.zeros((T, D.N), bool)
        for w in np.flatnonzero((D.rows >= t0) & (D.rows < t1)):
            r = eligible(w)
            if r is not None:
                score[D.rows[w] - t0, D.i[r]] = 1.0
                cost[D.rows[w] - t0, D.i[r]] = D.cost[r]
            if keep is not None:
                rule[D.rows[w] - t0] = True
                rule[D.rows[w] - t0, D.i[keep(w)]] = False
        maxd = maxd if keep is None else 10**6
        q = slice(t0, t1)
        out = books(s.O[q], s.H[q], s.L[q], np.nan_to_num(s.C[q]), s.A[q], s.V[q], rule, np.zeros(D.N), cost, score, s.dec[q].copy(), 0, T, slots, sm, tm, tr, maxd, 0.0, 1.0, slots,
                    np.zeros(T), comm, 10000.0, 1, np.arange(n) + 1000 * seed, 4000)
        return out[0]


def split(v):
    """"L3@20nb+" -> model L3, horizon 20, n = common noise removed, b = 500 biggest only, + = rank buffer"""
    m, x = v.split("@")
    return m, "".join(c for c in x if c.isdigit() or c in "nx"), "b" in x, x.endswith("+")


def show(D, stages, versions):
    data = {"20": D, "60": Data(60)}
    pred = {}
    first, last = STAGES[min(stages)][0], STAGES[max(stages)][1]
    years = range(first, last + 1)
    bot, E, I, B, R = Bot(D), {}, {}, {}, {}
    everyone = lambda w: np.arange(D.start[w], D.start[w + 1])
    biggest = lambda w: everyone(w)[D.big[everyone(w)]]
    for name, f in (("all", everyone), ("big", biggest)):
        R[name] = {Y: 100 * (bot.run(f, f"{Y}-01-01", f"{Y}-12-31", n=300)[:, -1].mean() / 1e4 - 1) for Y in years}
        R[name + " base"] = cohorts(D, f, False)
    for v in versions:
        m, tag, big, plus = split(v)
        if tag not in pred:
            pred[tag] = dict(np.load(f"../data/rounds_pred{tag}.npz"))
        d, p = data[tag.rstrip("nx")], pred[tag][m]
        if big:
            p = np.where(D.big, p, np.nan)
        ranked = np.where(np.isfinite(p), p, -np.inf)
        pick = lambda w, k=PICKS: (lambda r: r[np.isfinite(p[r])])(top(D, ranked, w, k))
        net = buffered(d, ranked if big else p)[0] if plus else cohorts(d, pick, True)
        E[v] = net - R["big base" if big else "all base"]
        I[v] = ic(d, p)
        keep = (lambda w: pick(w, KEEP)) if plus else None
        B[v] = {Y: 100 * (bot.run(pick, f"{Y}-01-01", f"{Y}-12-31", keep=keep)[:, -1].mean() / 1e4 - 1) for Y in years}
    E, I, B, R = pd.DataFrame(E, index=D.week_date), pd.DataFrame(I, index=D.week_date), pd.DataFrame(B), pd.DataFrame({k: R[k] for k in ("all", "big")})
    X = pd.DataFrame({v: B[v] - R["big" if split(v)[2] else "all"] for v in versions})
    for a, b, tag in [(*STAGES[s], f"stage {s}") for s in stages] + ([(first, last, "together")] if len(stages) > 1 else []):
        q = (E.index.year >= a) & (E.index.year <= b)
        t = pd.DataFrame({"excess %/yr": 5200 * E[q].mean(), "t": E[q].apply(nw), "IC": I[q].mean(), "t(IC)": I[q].apply(nw), "bot %/yr": B.loc[a:b].mean(), "bot - random": X.loc[a:b].mean(), "years beating random": (X.loc[a:b] > 0).sum()})
        print(f"\n{tag}: {a}-{b}   random books {R.loc[a:b, 'all'].mean():.1f} %/yr, from the 500 biggest {R.loc[a:b, 'big'].mean():.1f}\n" + t.round({"excess %/yr": 1, "t": 2, "IC": 4, "t(IC)": 1, "bot %/yr": 1, "bot - random": 1}).sort_values("t", ascending=False).to_string())
    return E, I, B, X


if __name__ == "__main__":
    t = time.time()
    D = Data(int(sys.argv[2].rstrip("nx")), "n" in sys.argv[2], "x" in sys.argv[2])
    if sys.argv[1] == "fit":
        fit(D)
    else:
        show(D, [int(x) for x in sys.argv[4:]], [v for x in sys.argv[3].split(",") for v in ([x] if "@" in x else [f"{m}@{x}" for m in ("S", "L1", "L3", "L10", "LU3", "N3", "A", "K")])])
    print("secs", round(time.time() - t))
