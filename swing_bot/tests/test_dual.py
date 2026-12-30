import pandas as pd
import pytest

from bot import dual as d

DAYS = pd.to_datetime(["2027-01-04", "2027-01-05", "2027-01-06"])


def orders(**k):
    r = {"decided_at": pd.Timestamp("2027-01-04 22:43", tz="UTC"), "us_day": pd.Timestamp("2027-01-04"), "symbol": "TEVA", "parity": 1000.0, "limit": 995.0, "eligible": 4}
    return pd.DataFrame([r | k])


def bars(opens, closes):
    return {"TEVA": pd.DataFrame({"open": opens, "close": closes}, index=DAYS)}


def test_an_order_is_filled_only_at_or_under_its_limit_and_only_after_it_was_written():
    r = d.results(orders(), bars([900.0, 990.0, 996.0], [1000.0, 1000.0, 1000.0])).set_index("day")
    assert list(r.index) == list(DAYS[1:])                        # the first day opened before the order existed
    assert r["filled"].tolist() == [True, False] and r["gross"].iloc[0] == pytest.approx(1000 / 990 - 1)


def test_a_stale_open_or_a_broken_price_is_not_a_trade():
    assert not d.results(orders(), bars([1.0, 990.0, 999.0], [990.0, 1000.0, 1000.0]))["filled"].any()
    assert not d.results(orders(), bars([1.0, 500.0, 999.0], [990.0, 1000.0, 1000.0]))["filled"].any()


def test_an_order_written_after_the_open_does_not_count():
    late = orders(decided_at=pd.Timestamp("2027-01-05 08:00", tz="UTC"))
    assert d.results(late, bars([1.0, 990.0, 990.5], [980.0, 1000.0, 1000.0]))["day"].tolist() == [DAYS[2]]


def test_parity_uses_only_the_new_york_close_of_an_earlier_day():
    home = pd.DataFrame({"close": 1.0}, index=DAYS)
    p = d.parity(home, pd.DataFrame({"close": [10.0, 20.0, 30.0]}, index=DAYS), pd.Series([3.0, 3.0, 3.0], index=DAYS))
    assert p.iloc[1:].tolist() == [3000.0, 6000.0] and pd.isna(p.iloc[0])


def test_the_report_subtracts_the_cost():
    r = d.results(orders(), bars([900.0, 990.0, 996.0], [1000.0, 1000.0, 1000.0]))
    t = d.render(r)
    assert "| עסקאות | 1 |" in t and f"{100 * (1000 / 990 - 1 - .0014) / 4:+.2f}%" in t and "עדיין אין" in d.render(r.iloc[:0])
