"""The Nasdaq 100 (QQQ) and the whole world (ACWI) beside the S&P 500, counted in the same way: bought at the open of the first day, with dividends after the fund's tax."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import trader as T
from .prices import fetch

FUNDS = {"QQQ": "נסדק 100", "ACWI": "מדד עולמי"}


@lru_cache(maxsize=8)
def prices(symbol: str, end: str) -> pd.DataFrame | None:
    try:
        return fetch(symbol, "2019-06-01", end)
    except Exception as e:                                   # only a line in a picture: the report goes on without it
        print(f"no prices of {symbol}:", e)
        return None


def worth(symbol: str, dates: list[str], q: pd.DataFrame | None = None) -> list[float]:
    """What the first 50,000 is worth at the close of every one of `dates`; empty when a price is missing."""
    q = prices(symbol, max(dates)) if dates and q is None else q
    if not dates or q is None or not pd.DatetimeIndex(dates).isin(q.index).all():
        return []
    m = T.from_first_open(T.moves(q), dates[0]).loc[dates[0]:]
    return [float(v) for v in (T.CAPITAL * (m["overnight"] * m["intraday"]).cumprod()).reindex(pd.DatetimeIndex(dates))]


def months(symbol: str, wanted: list[str], q: pd.DataFrame | None = None) -> tuple[pd.Series, list[float]] | None:
    """The simulated years, before tax like the other simulations: the worth every day, and the gain in percent at the end of each of `wanted` ("2019-07")."""
    q = prices(symbol, f"{wanted[-1]}-28") if q is None else q
    if q is None:
        return None
    a = q["close"] * q["factor"]
    v = T.CAPITAL * a.loc[f"{wanted[0]}-01":f"{wanted[-1]}-28"] / a[a.index < f"{wanted[0]}-01"].iloc[-1]
    ends = (100 * (v.groupby(v.index.strftime("%Y-%m")).last() / T.CAPITAL - 1)).reindex(wanted)
    return None if ends.isna().any() else (v, [round(float(x), 1) for x in ends])
