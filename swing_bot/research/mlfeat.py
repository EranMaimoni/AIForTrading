"""Cross-sectional feature set for the machine-learning candidate (price/volume only)."""

from load import *


def ml_features(P, F):
    V, O, H, L, C = [P[k] for k in ["valid", "o", "h", "l", "c"]]
    X = {}
    dv = P["dv"]
    r = F["ret1"]
    atrp = F["atr"] / C
    X["r1"] = r
    X["r5"] = C / F["l5"] - 1
    X["r21"] = C / F["l21"] - 1
    X["r63"] = C / F["l63"] - 1
    X["r126"] = C / F["l126"] - 1
    X["m12_1"] = F["mom"]
    X["m6_1"] = F["l21"] / F["l126"] - 1
    X["hi252"] = C / F["hi252"]
    X["hi20"] = C / F["hi20"]
    X["lo10"] = C / F["lo10"] - 1
    X["d20"] = C / F["s20"] - 1
    X["d50"] = C / F["s50"] - 1
    X["d200"] = C / F["s200"] - 1
    X["s50_200"] = F["s50"] / F["s200"] - 1
    X["atrp"] = atrp
    X["vol63"] = F["vol63"]
    X["volratio"] = rstd(np.nan_to_num(r).astype(np.float32), V, 10) / F["vol63"]
    X["rsi2"] = F["rsi2"]
    X["clv"] = (C - L) / np.maximum(H - L, 1e-9)
    X["gap"] = O / F["pc"] - 1
    X["vr5"] = sma(dv, V, 5, 5) / F["va50"]
    X["vr1"] = dv / F["va50"]
    X["ldv"] = np.log(F["mdv"])
    X["lpx"] = np.log(P["raw"])
    pos = (r > 0).astype(np.float32)
    X["fip"] = sma(pos, V, 126, 126)  # share of up days: smooth vs jumpy momentum
    mx = rmax(np.nan_to_num(r).astype(np.float32), V, 21, 1)
    X["max21"] = mx  # lottery demand
    X["on21"] = sma(np.nan_to_num(X["gap"]).astype(np.float32), V, 21, 21)
    X["id21"] = sma(np.nan_to_num(C / O - 1).astype(np.float32), V, 21, 21)
    X["same12"] = lagv(X["r21"].astype(np.float32), V, 231)  # same calendar month last year
    X["age"] = np.minimum(F["age"], 2000).astype(np.float32)
    return {k: np.asarray(v, dtype=np.float32) for k, v in X.items()}
