"""Risk measures of an account, next to its return. Everything is after costs."""
from __future__ import annotations

import numpy as np
import pandas as pd

YEAR, LEAST = 252, 60                                        # below 60 sessions a yearly ratio is only noise


def measures(value: pd.Series, spy: pd.Series, start: float, bills: float | pd.Series = 0.0) -> dict:
    """`value`, `spy`: worth at every close. `start`: the money at the beginning. `bills`: Treasury bill yield, percent a year.

    sharpe: yearly excess return over bills, per unit of volatility. sortino: the same, per unit of falling days only.
    fall: the deepest fall from a peak. under: the longest stretch of sessions below an earlier peak. beta: how much the
    account moves when SPY moves 1%. calmar: yearly return per percent of the deepest fall."""
    grow = lambda s: pd.Series(s.values / np.r_[start, s.values[:-1]] - 1, index=s.index)
    r, m, v = grow(value), grow(spy), np.r_[start, value.values]
    top = np.maximum.accumulate(v)
    under = longest = 0
    for x in v < top:
        under = under + 1 if x else 0
        longest = max(longest, under)
    fall = 100 * float((v / top - 1).min())
    out = {"sharpe": None, "sortino": None, "vol": None, "beta": None, "calmar": None, "fall": round(fall, 1), "under": int(longest), "days": len(r)}
    if len(r) < LEAST or r.std() == 0:
        return out
    x = r - (bills / 100 / YEAR)
    down = float(np.sqrt((np.minimum(x, 0) ** 2).mean()))
    year = 100 * ((v[-1] / start) ** (YEAR / len(r)) - 1)
    return out | {"sharpe": round(float(x.mean() / r.std() * YEAR ** 0.5), 2), "sortino": round(float(x.mean() / down * YEAR ** 0.5), 2) if down else None, "vol": round(100 * float(r.std()) * YEAR ** 0.5, 1),
                  "beta": round(float(np.cov(r, m)[0, 1] / m.var()), 2) if m.var() else None, "calmar": round(year / -fall, 2) if fall else None}


def trades(returns) -> dict:
    """win: percent of the trades that made money. factor: percent points won for every one lost."""
    r = np.asarray(returns, dtype=float)
    lost = -r[r < 0].sum()
    return {"win": round(100 * float((r > 0).mean())) if len(r) else None, "factor": round(float(r[r > 0].sum() / lost), 2) if lost else None}
