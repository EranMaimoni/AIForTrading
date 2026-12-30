from datetime import date

import pandas as pd
import pytest

from bot import analyst as a


def test_a_company_that_earns_exactly_its_cost_of_capital_is_worth_its_book():
    b, e = 100.0, 9.0
    second = (b + e * (1 - a.PAYOUT)) * a.COST_OF_EQUITY
    v = b
    # growth equal to retained profit keeps the return on capital at 9%, so there is no excess profit
    g = e * (1 - a.PAYOUT) / b
    held, value = b, a.fair_value(b, e, second, 5, a.LONG_GROWTH)
    assert value < v                                    # it grows by only 3% while keeping 65% of the profit: that destroys value
    assert g > a.LONG_GROWTH and held == 100


def test_more_profit_growth_or_a_longer_fade_is_worth_more():
    f = lambda e1=8, e2=9, fade=10: a.fair_value(20, e1, e2, fade)
    assert f(e1=9, e2=10.1) > f() and f(e2=10) > f() and f(fade=15) > f() > f(fade=5)


def test_growth_in_the_price_is_the_inverse_of_the_fair_value():
    price = a.fair_value(20, 8, 9, 10, 0.17)
    assert a.growth_in_price(price, 20, 8, 9, 10) == pytest.approx(0.17, abs=1e-6)
    assert a.growth_in_price(100, 20, -3, -1, 10) is None and a.growth_in_price(1e6, 20, 8, 9, 10) is None


def quarters(sales, op, shares):
    n = len(sales)
    return pd.DataFrame({"date": pd.date_range("2024-12-31", periods=n, freq="QE"), "period": "Quarter", "sales": sales, "gross_profit": [x / 2 for x in sales], "income_after_depreciation_and_amortization": op, "net_income": op, "average_shares": shares}, dtype=object).astype({"sales": float, "gross_profit": float, "income_after_depreciation_and_amortization": float, "average_shares": float})


def company(**change):
    row = lambda **k: pd.DataFrame([{"date": pd.Timestamp("2026-09-30"), "period": "Quarter"} | k])
    s = {"income": quarters([100.0] * 4 + [120.0] * 4, [20.0] * 4 + [30.0] * 4, [10.0] * 8), "assets": row(cash_and_equivalents=50.0), "equity": row(total_equity=400.0),
         "debts": row(long_term_debt=100.0), "cash": pd.DataFrame([{"date": pd.Timestamp("2025-12-31"), "period": "Year", "net_income": 80.0, "net_cash_from_operating_activities": 100.0, "property_and_equipment": -20.0}]),
         "now": {"Current Year": 10.0, "Next Year": 11.0}, "before": {"Next Year": 10.0}}
    return s | change


def test_the_file_on_a_company():
    m = a.measure(company(), 100.0, date(2026, 12, 1))
    assert m["cap"] == 1000 and m["growth"][-1] == pytest.approx(.2) and m["margin"] == pytest.approx(.25) and m["margin_before"] == pytest.approx(.2)
    assert m["roic"] == pytest.approx(120 * .79 / 450) and m["fade"] == 15 and m["free_yield"] == pytest.approx(.08) and m["revision"] == pytest.approx(.1)
    assert m["flags"] == []


def test_red_flags_are_raised():
    m = a.measure(company(before={"Next Year": 14.0}), 100.0, date(2027, 4, 1))
    assert any("late filing" in f for f in m["flags"]) and any("forecast was cut" in f for f in m["flags"])
    m = a.measure(company(income=quarters([100.0] * 7 + [80.0], [-1.0] * 8, [10.0] * 4 + [12.0] * 4)), 100.0, date(2026, 12, 1))
    assert {"operating loss in the last 12 months", "20% more shares in a year", "sales fell 20% in the last quarter"} <= set(m["flags"]) and m["fade"] == 5


def test_a_split_is_not_dilution():
    d = pd.Series(pd.date_range("2025-03-31", periods=6, freq="QE")); split = pd.Series({pd.Timestamp("2026-04-06"): 25.0})
    assert a.split_shares(pd.Series([10, 10, 10, 10, 10, 240.0]), d, split).tolist() == [250, 250, 250, 250, 250, 240]
    assert a.split_shares(pd.Series([10, 10, 10, 10, 250, 245.0]), d, split).tolist() == [250, 250, 250, 250, 250, 245]
    assert a.split_shares(pd.Series([10.0] * 6), d, pd.Series({pd.Timestamp("2026-07-06"): 2.0})).tolist() == [20.0] * 6


def idea(**k):
    r = dict(zip(a.FIELDS, ("2027-01-04T22:00:00+00:00", "2027-01-05", "buy", "AAA", "chips", "2027-01-04", "c", "w", "b", "36", "https://a.com/1 https://b.com/2 https://a.com/3", "0.6:0.25", "1.6:0.5", "2.2:0.25", "", "1.2")))
    return r | k


def test_expected_return_and_balance():
    year, balance = a.outlook(idea())
    assert year == pytest.approx((.25 * .6 + .5 * 1.6 + .25 * 2.2) ** (1 / 3) - 1) and balance == pytest.approx((.5 * .6 + .25 * 1.2) / (.25 * .4))


def test_rules_refuse_what_they_should():
    m = {"price": 50.0, "bars": pd.DataFrame({"dollar_volume": [1e9] * 60}), "flags": []}; empty = {"open": {}, "days": []}; day = date(2027, 1, 4)
    go = lambda r, m=m, ideas=(): " ".join(a.check(r, m, list(ideas), empty, day))
    assert go(idea()) == ""
    assert "three sources" in go(idea(sources="https://a.com/1 https://b.com/2"))
    assert "bad case" in go(idea(bear="0.6:0.1", base="1.6:0.65")) and "bad case" in go(idea(bear="0.9:0.25"))
    assert "add up" in go(idea(base="1.6:0.6")) and "horizon" in go(idea(months="6"))
    assert "expected return" in go(idea(base="1.2:0.5", bull="1.5:0.25")) and "red flags" in go(idea(), m | {"flags": ["x"]})
    assert go(idea(flags="answered"), m | {"flags": ["x"]}) == "" and "volume" in go(idea(), m | {"price": 3.0})
    assert "this sector" in go(idea(session="2027-01-09"), ideas=[idea(symbol=s) for s in "BCDE"]) and "per session" in go(idea(), ideas=[idea(symbol=s, theme=s) for s in "BC"])
    assert go(idea(action="reject", base="1.1:0.5", bull="1.2:0.25"), m | {"flags": ["x"]}) == ""
