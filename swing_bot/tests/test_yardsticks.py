"""The other indexes of the charts."""
import pandas as pd
import pytest

from bot import yardsticks as Y


def bars():
    days = pd.DatetimeIndex(["2026-11-30", "2026-12-30", "2026-12-31", "2027-01-04"])
    return pd.DataFrame({"open": [90, 99, 100, 110.0], "close": [100, 99, 105, 121.0], "factor": 1.0, "dividend": 0.0}, index=days)


def test_the_money_enters_at_the_first_open_and_a_missing_day_hides_the_line(monkeypatch):
    assert Y.worth("X", ["2026-12-31", "2027-01-04"], bars()) == pytest.approx([52500, 60500])
    assert Y.worth("X", ["2026-12-31", "2027-01-05"], bars()) == [] and Y.worth("X", []) == []
    monkeypatch.setattr(Y, "fetch", lambda *a: 1 / 0)
    Y.prices.cache_clear()
    assert Y.worth("QQQ", ["2026-12-31"]) == [] and Y.months("QQQ", ["2026-12"]) is None
    Y.prices.cache_clear()


def test_the_past_starts_at_the_close_before_it():
    q = bars().rename(index={pd.Timestamp("2026-12-31"): pd.Timestamp("2026-12-28")}).sort_index()
    v, ends = Y.months("X", ["2026-12"], q)
    assert len(v) == 1 and ends == [5.0]                                              # from 100 at the end of November to 105
