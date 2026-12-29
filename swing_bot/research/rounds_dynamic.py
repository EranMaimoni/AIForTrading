"""Improvement tried after stage 3, asked for by the user: strategies that change with the market.
Every week the weights are learned again, only from outcomes that are already known at that close.
 W13 W26 W52 W156  recent weeks count more; the number is the half-life in weeks
 R                 learns from the past weeks whose market looked most like today (trend, volatility, spread between stocks)
 WU26, RU          the same without the limit that a weight may not contradict the economic story
The predictions are added to rounds_pred20nx.npz. Prints nothing about results."""
import sys, time
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from rounds import Data, RIDGE

NEAREST = 0.25      # share of the past weeks used by R
MIN_WEEKS = 48


def moments(D):
    ok, K = D.has_y, D.X.shape[1]
    XX, Xy, n = np.zeros((D.W, K, K)), np.zeros((D.W, K)), np.zeros(D.W)
    for w in range(D.W):
        r = slice(D.start[w], D.start[w + 1])
        x, y = D.X[r][ok[r]].astype(float), D.y[r][ok[r]].astype(float)
        XX[w], Xy[w], n[w] = x.T @ x, x.T @ y, len(x)
    return XX, Xy, n


def solve(XX, Xy, n, om, signed):
    s = (om * n).sum()
    a = np.tensordot(om, XX, 1) / s + RIDGE * np.eye(XX.shape[1])
    c = om @ Xy / s
    if not signed:
        return np.linalg.solve(a, c)
    l = cholesky(a, lower=True)
    return nnls(l.T, solve_triangular(l, c, lower=True))[0]


def market_state(D):
    """trend, volatility and spread between stocks at each decision, each as a percentile of its own past"""
    q = pd.Series(D.spy)
    last_month = np.full(D.W, np.nan)
    for w in range(4, D.W):
        r = np.arange(D.start[w], D.start[w + 1])
        if len(r):
            x = np.ones(len(r))
            for k in range(1, 5):
                x = x * (1 + np.nan_to_num(D.week[w - k][D.i[r]]))
            last_month[w] = np.std(x - 1)
    s = pd.DataFrame({"trend": (q / q.rolling(200).mean() - 1).values[D.rows], "vol": np.log(q).diff().rolling(63).std().values[D.rows], "spread": last_month})
    return s.expanding(52).rank(pct=True).values


def main(D):
    XX, Xy, n = moments(D)
    state = market_state(D)
    names = {"W13": 13, "W26": 26, "W52": 52, "W156": 156, "WU26": 26}
    out = {k: np.full(len(D.w), np.nan, np.float32) for k in [*names, "R", "RU"]}
    B = {k: np.full((D.W, D.X.shape[1]), np.nan) for k in out}
    age = np.arange(D.W)
    for w in range(D.W):
        r = slice(D.start[w], D.start[w + 1])
        known = np.flatnonzero((D.rows + 20 <= D.rows[w]) & (n > 100))
        if len(known) < MIN_WEEKS or r.start == r.stop:
            continue
        for k, h in names.items():
            om = np.zeros(D.W)
            om[known] = 0.5 ** ((w - age[known]) / h)
            B[k][w] = solve(XX, Xy, n, om, k != "WU26")
        z = known[np.isfinite(state[known]).all(1)]
        if len(z) >= 104 and np.isfinite(state[w]).all():
            d = ((state[z] - state[w]) ** 2).sum(1)
            near = z[np.argsort(d, kind="stable")[: max(MIN_WEEKS, int(NEAREST * len(z)))]]
            om = np.zeros(D.W)
            om[near] = 1.0
            B["R"][w], B["RU"][w] = solve(XX, Xy, n, om, True), solve(XX, Xy, n, om, False)
        for k in out:
            out[k][r] = D.X[r] @ B[k][w]
    f = "../data/rounds_pred20nx.npz"
    P = dict(np.load(f))
    P.update(out)
    np.savez(f, **P)
    np.savez("../data/rounds_dynamic_weights.npz", names=np.array(D.names), dates=D.week_date.values, state=state, **B)


if __name__ == "__main__":
    t = time.time()
    main(Data(20, True, True))
    print("secs", round(time.time() - t))
