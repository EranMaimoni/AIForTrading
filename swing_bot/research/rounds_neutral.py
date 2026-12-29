"""Improvement after stage 2: take the common, correlated noise out of the signals and of the target.
Every week the 1000 stocks get loadings on 10 statistical groups (principal components of the last 252 daily returns, known at the
decision), on beta and on volatility. Signals and outcomes are replaced by what is left after a cross-sectional regression on them."""
import sys, time
import numpy as np
import pandas as pd
from rounds import Data, NAMES

GROUPS = 10


def loadings(C, V, t, i, calm, beta):
    c = np.where(V[t - 252 : t + 1][:, i], C[t - 252 : t + 1][:, i], np.nan).astype(float)
    c = pd.DataFrame(c).ffill().values
    r = np.nan_to_num(c[1:] / c[:-1] - 1)
    r = np.clip(r, -0.25, 0.25)
    r = r / (r.std(0) + 1e-9)
    r -= r.mean(1, keepdims=True)
    _, vec = np.linalg.eigh(r @ r.T)
    v = r.T @ vec[:, -GROUPS:]
    v /= np.linalg.norm(v, axis=0) + 1e-12
    return np.column_stack([np.ones(len(i)), calm, beta, v])


def main():
    p = np.load("../data/panel95.npz", allow_pickle=True)
    C, V = p["c"], p["valid"]
    D, D60 = Data(20), Data(60)
    Xn, y20, y60 = np.zeros_like(D.X), np.zeros(len(D.w), np.float32), np.zeros(len(D.w), np.float32)
    a, b = NAMES.index("calm"), NAMES.index("lowbeta")
    share = []
    for w in range(D.W):
        r = np.arange(D.start[w], D.start[w + 1])
        if len(r) < 100:
            continue
        B = loadings(C, V, D.rows[w], D.i[r], D.X[r, a], D.X[r, b])
        q, _ = np.linalg.qr(B)
        clean = lambda x: x - q @ (q.T @ x)
        Xn[r] = clean(D.X[r].astype(float))
        for d, out in ((D, y20), (D60, y60)):
            ok = d.has_y[r]
            if ok.sum() > 100:
                qo, _ = np.linalg.qr(B[ok])
                y = d.y[r][ok].astype(float)
                e = y - qo @ (qo.T @ y)
                out[r[ok]] = pd.Series(e).rank(pct=True).values - 0.5
                if d is D:
                    share.append((D.year[w], 1 - e.var() / y.var()))
    np.savez("../data/rounds_neutral.npz", X=Xn, y20=y20, y60=y60)
    s = pd.DataFrame(share, columns=["year", "share"])
    s = s[s.year <= 2012]
    print("share of the outcome explained by the common groups, 1996-2012:", round(s.share.mean(), 3), "| what random groups would explain:", round(13 / 1000, 3))


if __name__ == "__main__":
    t = time.time()
    main()
    print("secs", round(time.time() - t))
