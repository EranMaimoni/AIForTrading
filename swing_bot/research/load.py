import numpy as np, pandas as pd, os, warnings

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
from feats import *


def load(path="../data/panel.npz"):
    z = np.load(path, allow_pickle=True)
    P = {k: z[k] for k in ["valid", "o", "h", "l", "c", "raw", "dv", "src", "syms"]}
    P["dates"] = pd.DatetimeIndex(z["dates"])
    P["c"] = np.where(P["valid"], P["c"], np.nan).astype(np.float32)
    return P


def features(P):
    V, O, H, L, C, raw, dv = [P[k] for k in ["valid", "o", "h", "l", "c", "raw", "dv"]]
    F = {}
    F["mdv"] = rmedian(dv, V, 20, 1)
    tr, pc = truerange(H, L, C, V)
    tr[~np.isfinite(tr)] = 0
    F["atr"] = wilder(tr, V, 14)
    F["ret1"] = (C / pc - 1).astype(np.float32)
    F["pc"] = pc
    for n in (5, 20, 50, 200):
        F[f"s{n}"] = sma(C, V, n, n)
    F["rsi2"] = rsi(C, V, 2)
    F["hi252"] = rmax(H, V, 252, 1)
    F["hi20"] = rmax(H, V, 20, 1)
    F["hi55"] = rmax(H, V, 55, 1)
    F["lo10"] = rmax(L, V, 10, -1)
    F["ath"] = np.fmax.accumulate(np.where(V, H, -np.inf), axis=0).astype(np.float32)
    for n in (5, 21, 63, 126, 252):
        F[f"l{n}"] = lagv(C, V, n)
    F["va50"] = sma(dv, V, 50, 50)
    F["age"] = np.cumsum(V, axis=0).astype(np.int32)
    F["vol63"] = rstd(np.log1p(np.nan_to_num(F["ret1"], nan=0, posinf=0, neginf=0)).astype(np.float32), V, 63)
    F["mom"] = (F["l21"] / F["l252"] - 1).astype(np.float32)  # 12-1 momentum
    F["U"] = V & (raw >= 5) & (F["mdv"] >= 1e7) & (F["age"] >= 253)
    # cost per side: half spread + impact + commission, by liquidity
    m = F["mdv"]
    F["cost"] = np.where(m >= 2e8, 0.0005, np.where(m >= 5e7, 0.0010, np.where(m >= 2e7, 0.0015, 0.0025))).astype(np.float32)
    # percentile rank of momentum inside the universe
    x = np.where(F["U"], F["mom"], np.nan)
    F["momrk"] = pd.DataFrame(x).rank(axis=1, pct=True).values.astype(np.float32)
    x = np.where(F["U"], C / F["l5"] - 1, np.nan)
    F["r5rk"] = pd.DataFrame(x).rank(axis=1, pct=True).values.astype(np.float32)
    return F


def lag1(X):
    R = np.roll(X, 1, axis=0)
    R[0] = 0 if X.dtype != bool else False
    return R


def signals(P, F):
    V, O, H, L, C = [P[k] for k in ["valid", "o", "h", "l", "c"]]
    U = F["U"]
    atr = F["atr"]
    up = C > F["s200"]
    rng = np.maximum(H - L, 1e-9)
    clv = (C - L) / rng
    S = {}
    volx = P["dv"] / lag1(F["va50"])
    S["A_rsi2_dip"] = U & up & (F["rsi2"] < 10)
    S["B_52w_break"] = U & (H >= F["hi252"]) & (C >= lag1(F["hi252"])) & (volx >= 1.5) & up
    S["C_ath_trend"] = U & (C >= lag1(F["ath"])) & (F["age"] >= 253)
    S["D_mom_pull"] = U & (F["momrk"] >= 0.8) & (C > F["s200"]) & (F["s50"] > F["s200"]) & (F["rsi2"] < 15) & (C > F["s50"] * 0.97)
    S["E_gap_vol"] = U & (F["ret1"] >= 0.08) & (O / F["pc"] - 1 >= 0.04) & (volx >= 3) & (clv >= 0.5) & (C > F["s50"])
    S["F_mom_top10"] = U & (F["momrk"] >= 0.9) & up
    S["G_rev5"] = U & (F["r5rk"] <= 0.05)
    cont = (F["atr"] / C) < 0.75 * lagv(np.where(V, F["atr"] / C, np.nan).astype(np.float32), V, 50)
    S["H_vcp_break"] = (
        U
        & (C >= lag1(F["hi20"]))
        & (C >= 0.85 * F["hi252"])
        & (C / F["l63"] - 1 >= 0.0)
        & (F["l21"] / F["l126"] - 1 >= 0.25)
        & lag1(cont)
        & (volx >= 1.3)
    )
    S["R_uptrend_all"] = U & up
    S["R_universe"] = U.copy()
    return S
