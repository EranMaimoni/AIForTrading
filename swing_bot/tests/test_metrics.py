import numpy as np
import pandas as pd
import pytest

from bot.metrics import measures, trades


def test_measures_by_hand():
    s = lambda v: pd.Series(np.array(v, dtype=float))
    m = measures(s([110, 88, 99, 121]), s([100, 100, 100, 100]), 100)
    assert m["fall"] == -20 and m["under"] == 2 and m["sharpe"] is None              # four sessions are not a Sharpe ratio
    r = np.tile([0.02, -0.01], 100)
    a, b = s(100 * np.cumprod(1 + r)), s(100 * np.cumprod(1 + r / 2))
    m = measures(a, b, 100, 2.52)
    assert m["sharpe"] == pytest.approx((0.005 - 0.0001) / r.std(ddof=1) * 252 ** 0.5, abs=0.01) and m["beta"] == 2 and m["fall"] == -1
    assert m["sortino"] > m["sharpe"]
    assert measures(b, b, 100)["beta"] == 1


def test_trades():
    assert trades([10, -5, 5, -5]) == {"win": 50, "factor": 1.5} and trades([]) == {"win": None, "factor": None} and trades([3])["factor"] is None
