"""Protocol 34, step 1: for every month end the ten best of the 500 most traded stocks that were large a year earlier too, and their prices a year back and a year on.

    python winners_risk_data.py PANEL OUT FROM TO
"""
import sys

import numpy as np
import pandas as pd

z = np.load(sys.argv[1], allow_pickle=True)
days, syms = pd.DatetimeIndex(z["dates"]), z["syms"].astype(str)
C, O, RAW, DV = (z[k].astype(np.float32) for k in ("c", "o", "raw", "dv"))
ends = pd.Series(np.arange(len(days)), days).groupby(days.to_period("M")).last()
ends = [i for i in ends if i >= 316 and sys.argv[3] <= str(days[i].date()) <= sys.argv[4]]
out = {k: [] for k in ("at", "names", "gain", "c", "o")}
for i in ends:
    with np.errstate(all="ignore"):
        dv = np.nan_to_num(np.nanmedian(DV[i - 62:i + 1], axis=0))
        seen = np.isfinite(C[i - 252:i + 1]).sum(0) >= 250
        ok = seen & np.isfinite(C[i]) & (RAW[i] >= 5)
        before = np.nan_to_num(np.nanmedian(DV[i - 314:i - 251], axis=0))                  # already large a year earlier, as a member of the index is
        ok &= before >= np.sort(before)[-700]
        top = np.argsort(-np.where(ok, dv, 0))[:500]
        g = C[i, top] / C[i - 252, top] - 1
    best = top[np.argsort(-np.nan_to_num(g, nan=-9))[:10]]
    w = slice(i - 252, min(i + 254, len(days)))
    pad = lambda a: np.pad(a, ((0, 506 - len(a)), (0, 0)), constant_values=np.nan)
    out["at"].append(str(days[i].date())); out["names"].append(syms[best]); out["gain"].append(C[i, best] / C[i - 252, best] - 1)
    out["c"].append(pad(C[w][:, best])); out["o"].append(pad(O[w][:, best]))
np.savez(sys.argv[2], days=days.values, **{k: np.array(v) for k, v in out.items()})
a = out["at"]
print(len(a), a[0], a[-1]); [print(a[j], *(f"{n} {100 * g:.0f}%" for n, g in zip(out["names"][j][:5], out["gain"][j][:5]))) for j in range(0, len(a), max(1, len(a) // 24))]
