"""Panel + indicator helpers. Arrays are [T,N] float32; everything at row t uses data up to and including the close of t."""

import numpy as np, pandas as pd, numba as nb


@nb.njit(parallel=True, cache=True)
def sma(X, V, n, minv):
    T, N = X.shape
    R = np.full((T, N), np.nan, np.float32)
    for i in nb.prange(N):
        s = 0.0
        c = 0
        buf = np.zeros(n)
        k = 0
        for t in range(T):
            if not V[t, i]:
                continue
            x = X[t, i]
            if c >= n:
                s -= buf[k]
            buf[k] = x
            s += x
            k = (k + 1) % n
            c += 1
            if c >= minv:
                R[t, i] = s / min(c, n)
    return R


@nb.njit(parallel=True, cache=True)
def wilder(X, V, n):
    T, N = X.shape
    R = np.full((T, N), np.nan, np.float32)
    for i in nb.prange(N):
        c = 0
        a = 0.0
        for t in range(T):
            if not V[t, i]:
                continue
            x = X[t, i]
            c += 1
            if c <= n:
                a += x / n
            else:
                a += (x - a) / n
            if c >= n:
                R[t, i] = a
    return R


@nb.njit(parallel=True, cache=True)
def lagv(X, V, n):
    """value n valid bars ago"""
    T, N = X.shape
    R = np.full((T, N), np.nan, np.float32)
    for i in nb.prange(N):
        buf = np.zeros(n + 1)
        c = 0
        for t in range(T):
            if not V[t, i]:
                continue
            buf[c % (n + 1)] = X[t, i]
            c += 1
            if c > n:
                R[t, i] = buf[(c - 1 - n) % (n + 1)]
    return R


@nb.njit(parallel=True, cache=True)
def rmax(X, V, n, sign):
    """rolling max (sign=1) / min (sign=-1) of the last n valid bars incl. today; nan until n bars"""
    T, N = X.shape
    R = np.full((T, N), np.nan, np.float32)
    for i in nb.prange(N):
        qv = np.zeros(T)
        qi = np.zeros(T, np.int64)
        h = 0
        e = 0
        c = 0
        for t in range(T):
            if not V[t, i]:
                continue
            x = X[t, i] * sign
            while e > h and qv[e - 1] <= x:
                e -= 1
            qv[e] = x
            qi[e] = c
            e += 1
            c += 1
            while qi[h] <= c - 1 - n:
                h += 1
            if c >= n:
                R[t, i] = qv[h] * sign
    return R


@nb.njit(parallel=True, cache=True)
def rstd(X, V, n):
    T, N = X.shape
    R = np.full((T, N), np.nan, np.float32)
    for i in nb.prange(N):
        buf = np.zeros(n)
        k = 0
        c = 0
        s = 0.0
        q = 0.0
        for t in range(T):
            if not V[t, i]:
                continue
            x = X[t, i]
            if x != x:
                x = 0.0
            if c >= n:
                s -= buf[k]
                q -= buf[k] ** 2
            buf[k] = x
            s += x
            q += x * x
            k = (k + 1) % n
            c += 1
            if c >= n:
                R[t, i] = np.sqrt(max(q / n - (s / n) ** 2, 0.0))
    return R


@nb.njit(parallel=True, cache=True)
def rmedian(X, V, n, step):
    """rolling median, refreshed every bar"""
    T, N = X.shape
    R = np.full((T, N), np.nan, np.float32)
    for i in nb.prange(N):
        buf = np.zeros(n)
        c = 0
        for t in range(T):
            if not V[t, i]:
                continue
            buf[c % n] = X[t, i]
            c += 1
            if c >= n:
                R[t, i] = np.median(buf)
    return R


def truerange(H, L, C, V):
    pc = lagv(C, V, 1)
    return np.fmax(H - L, np.fmax(np.abs(H - pc), np.abs(L - pc))).astype(np.float32), pc


def rsi(C, V, n):
    pc = lagv(C, V, 1)
    d = C - pc
    d[~np.isfinite(d)] = 0
    u = wilder(np.maximum(d, 0).astype(np.float32), V, n)
    w = wilder(np.maximum(-d, 0).astype(np.float32), V, n)
    return (100 * u / np.maximum(u + w, 1e-9)).astype(np.float32)
