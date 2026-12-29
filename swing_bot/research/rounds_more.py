"""Improvement tried after stage 3: three more signals, each documented with an economic story before 2020.
 day_mom  12-month return earned while the market is open, last month skipped   -> continues (slow reaction to informed trading)
 day_rev  last month's return earned while the market is open                  -> reverses (price pressure from trading)
 season   average return in the same calendar weeks of the last 2-10 years      -> repeats (flows that recur every year)
They are ranked and cleaned from the common noise exactly like the others (rounds_neutral.py)."""
import time
import numba as nb
import numpy as np
import pandas as pd
from rounds import Data, NAMES
from rounds_data import ranks
from rounds_neutral import loadings

MORE = ["day_mom", "day_rev", "season"]


@nb.njit(parallel=True, cache=True)
def more_rows(O, C, V, M, rows):
    T, N = C.shape
    out = np.full((3, len(rows), N), np.nan, np.float32)
    for i in nb.prange(N):
        idx = np.flatnonzero(V[:, i])
        n = len(idx)
        if n < 253:
            continue
        c, m, day = np.empty(n), np.empty(n), np.empty(n)
        for k in range(n):
            t = idx[k]
            c[k], m[k], day[k] = C[t, i], M[t], np.log(C[t, i] / O[t, i])
        for w in range(len(rows)):
            t = rows[w]
            if not V[t, i]:
                continue
            k = np.searchsorted(idx, t)
            if k < 252:
                continue
            out[0, w, i] = day[k - 251 : k - 20].sum()
            out[1, w, i] = -day[k - 20 : k + 1].sum()
            s, q = 0.0, 0
            for y in range(1, 11):
                a = k - 252 * y
                if a < 0:
                    break
                s += (c[a + 20] / c[a] - 1) - (m[a + 20] / m[a] - 1)
                q += 1
            if q >= 2:
                out[2, w, i] = s / q
    return out


def main():
    p = np.load("../data/panel95.npz", allow_pickle=True)
    O, C, V = p["o"], p["c"], p["valid"]
    D, Dn = Data(20), Data(20, True)
    S = more_rows(O, C, V, D.spy.astype(float), D.rows)
    U = np.zeros((D.W, D.N), bool)
    U[D.w, D.i] = True
    R = np.stack([ranks(np.where(U, s, np.nan))[D.w, D.i] for s in S], 1)
    a, b = NAMES.index("calm"), NAMES.index("lowbeta")
    Xn = np.zeros_like(R)
    for w in range(D.W):
        r = np.arange(D.start[w], D.start[w + 1])
        if len(r) >= 100:
            q, _ = np.linalg.qr(loadings(C, V, D.rows[w], D.i[r], D.X[r, a], D.X[r, b]))
            Xn[r] = R[r] - q @ (q.T @ R[r])
    np.savez("../data/rounds_more.npz", X=np.column_stack([Dn.X, Xn]).astype(np.float32), y20=Dn.y, names=np.array(NAMES + MORE))
    k = 1234
    r = D.start[k] + 77
    i, t = D.i[r], D.rows[k]
    ix = np.flatnonzero(V[: t + 1, i])
    c, o = C[ix, i].astype(float), O[ix, i].astype(float)
    print("by hand", round(np.log(c / o)[-252:-21].sum(), 4), round(-np.log(c / o)[-21:].sum(), 4), "| code", S[0, k, i].round(4), S[1, k, i].round(4))
    spy = D.spy[ix]
    z = [c[-1 - 252 * y + 20] / c[-1 - 252 * y] - spy[-1 - 252 * y + 20] / spy[-1 - 252 * y] for y in range(1, 11) if len(c) > 252 * y]
    print("season by hand", round(np.mean(z), 5), "| code", S[2, k, i].round(5), "years", len(z))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("secs", round(time.time() - t0))
