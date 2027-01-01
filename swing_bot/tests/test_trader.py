from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from bot import trader as T
from bot.broker import Order

DAY = {"split": 1.0, "dividend": 0.0}
FLAT = {"overnight": 1.0, "intraday": 1.0}


def bar(o, h, l, c, **k):
    return DAY | {"open": o, "high": h, "low": l, "close": c} | k


def test_without_trades_the_book_is_spy():
    b = T.new_books()["short"]
    for _ in range(3):
        b.session("2026-01-05", lambda s: None, {"overnight": 1.01, "intraday": 0.98})
    assert b.equity == pytest.approx(T.CAPITAL * 0.2 * (1.01 * 0.98) ** 3)


def test_a_trade_pays_the_commission_on_the_stock_and_on_spy_both_ways():
    b = T.new_books()["short"]
    b.orders.append(Order("X", "2026-01-05", 1.0, 0.0, 100.0))
    b.session("2026-01-05", lambda s: bar(100, 101, 99, 100), FLAT)
    p, value = b.positions[0], T.CAPITAL * 0.2 / 3
    assert (p.stop, p.target) == (97, 103)
    assert b.equity == pytest.approx(T.CAPITAL * 0.2 - 2 * T.COMMISSION - (value + T.COMMISSION) * T.SPY_COST)
    p.exit_reason = "time"
    before = b.equity
    b.session("2026-01-06", lambda s: bar(100, 101, 99, 100), FLAT)
    assert before - b.equity == pytest.approx(2 * T.COMMISSION + (value - T.COMMISSION) * T.SPY_COST)


def test_a_position_does_not_earn_spy_and_a_dividend_is_not_an_order():
    b = T.new_books()["short"]
    b.orders.append(Order("X", "2026-01-05", 5.0, 0.0, 100.0))
    b.session("2026-01-05", lambda s: bar(100, 101, 99, 100), FLAT)
    cash, shares = b.cash, b.positions[0].shares
    b.session("2026-01-06", lambda s: bar(99, 100, 98, 99, dividend=1.0), {"overnight": 1.1, "intraday": 1.0})
    assert b.equity == pytest.approx(cash * 1.1 + shares * (99 + 1 - T.STOCK_TAX))


def table(n=1200, seed=0):
    r = np.random.default_rng(seed)
    x = pd.DataFrame({"price": 50.0, "traded": True, "bars": 253, "atr": 1.0, "money": np.arange(n, 0, -1) * 1e6, "above200": True, "week": r.normal(size=n), "quarter": r.normal(size=n)}, index=[f"S{k}" for k in range(n)])
    return x


def test_decide_fills_each_sleeve_and_never_buys_a_stock_twice():
    x, books = table(), T.new_books()
    x["quarter"] = -x["week"]                      # both price sleeves want the same stocks
    company = pd.Series(np.arange(1200.0), index=x.index)
    rows = T.decide(books, x, company, "2026-01-05", {"short", "medium", "long"})
    names = [r["symbol"] for r in rows]
    assert [len(b.orders) for b in books.values()] == [3, 5, 7] and len(set(names)) == 15
    best = set(company.head(500).nlargest(T.KEEP).index)
    assert set(T.best_known(x, company)) == best
    assert set(names[:3]) == set(x.head(500)["week"].drop([k for k in x.index[:500] if k not in best]).nsmallest(3).index)      # only the most traded, with the best information
    assert T.decide(books, x, company, "2026-01-06", {"short", "medium", "long"}) == []


def test_only_the_sleeves_that_are_due_decide_and_missing_information_buys_nothing():
    x, books = table(), T.new_books()
    T.decide(books, x, None, "2026-01-05", {"short"})
    assert not books["short"].orders                         # never by the price alone (protocol 26)
    T.decide(books, x, pd.Series(1.0, index=x.index[:200]), "2026-01-05", {"short"})
    assert [len(b.orders) for b in books.values()] == [3, 0, 0]
    T.decide(books, x, None, "2026-01-05", {"long"})
    assert not books["long"].orders


def test_a_long_position_is_sold_when_its_score_falls():
    x, books = table(), T.new_books()
    b = books["long"]
    for s in ("S0", "S1"):
        b.orders.append(Order(s, "2026-01-05", 1.0, 0.0, 50.0))
    b.session("2026-01-05", lambda s: bar(50, 51, 49, 50), FLAT)
    score = pd.Series(1.0, index=x.index)
    score["S0"], score["S1"] = 9, -9
    T.decide(books, x, score, "2026-01-06", {"long"})
    assert {p.symbol: p.exit_reason for p in b.positions} == {"S0": "", "S1": "rank"}


def test_measure_uses_only_the_window_and_finds_the_fall():
    days = pd.bdate_range("2025-01-01", periods=300)
    c = pd.DataFrame({"UP": np.linspace(50, 100, 300), "DIP": np.r_[np.linspace(50, 100, 295), 98, 96, 94, 92, 90]}, index=days)
    x = T.measure(c, c * 1.01, c * 0.99, c * 0 + 1e8)
    assert x["above200"].all() and x.loc["DIP", "week"] < 0 < x.loc["UP", "week"]
    assert list(T.choose("S2", x, None).index) == ["DIP"]
    assert x["atr"].between(1, 4).all() and (x["bars"] == 253).all()


def test_when_each_sleeve_decides():
    tuesday, wednesday, next_tuesday = date(2026, 12, 29), date(2026, 12, 30), date(2027, 1, 5)
    s = {"decided": {}}
    assert T.due_now(s, tuesday, "2026-12-30") == {"short", "medium", "long"}
    assert T.due_now(s, tuesday, "2026-12-31") == {"medium", "long"}           # a day late: the daily sleeve waits
    s = {"decided": dict.fromkeys(T.SLEEVES, str(tuesday))}
    assert T.due_now(s, tuesday, "2026-12-30") == set()
    assert T.due_now(s, wednesday, "2026-12-31") == {"short"}
    assert T.due_now(s, date(2027, 1, 4), "2027-01-05") == {"short"}
    assert T.due_now(s, next_tuesday, "2027-01-06") == {"short", "medium", "long"}


def test_state_survives_a_round_trip_and_the_report_renders(tmp_path):
    import json
    books = T.new_books()
    books["short"].orders.append(Order("X", "2026-01-05", 1.0, 0.0, 100.0))
    state = {"started": "2026-01-02", "last_session": "2026-01-02", "spy": T.CAPITAL, "decided": {}, "books": books}
    (tmp_path / "state.json").write_text(json.dumps(state | {"books": [b.to_dict() for b in books.values()]}))
    again = T.load(tmp_path / "state.json")
    assert again["books"]["short"].orders == books["short"].orders and isinstance(again["books"]["long"], T.Sleeve)
    pd.DataFrame([{"date": "2026-01-05", "trader": 1.01 * T.CAPITAL, "spy": 1.005 * T.CAPITAL, "trader_day_pct": 1.0, "spy_day_pct": 0.5}]).to_csv(tmp_path / "equity.csv", index=False)
    text = T.render(again, tmp_path)
    assert "2026-01-05" in text and "+0.50%" in text and "97.00" in text


def test_one_medium_slot_is_kept_for_the_best_rising_fund():
    x = table()
    funds = pd.DataFrame({c: x[c].iloc[0] for c in x}, index=["QQQ", "IBIT", "XLE"])
    funds["quarter"], funds["above200"] = [0.5, 0.9, 5.0], [True, True, False]
    x = pd.concat([x, funds])
    books = T.new_books()
    rows = T.decide(books, x, pd.Series(np.arange(1200.0), index=x.index[:1200]), "2026-01-05", {"medium"})
    assert rows[0]["symbol"] == "IBIT" and len(rows) == 5 and not {"QQQ"} & {r["symbol"] for r in rows}
    books = T.new_books()
    x["above200"] = False
    assert "IBIT" not in [r["symbol"] for r in T.decide(books, x, None, "2026-01-05", {"medium"})]


def test_a_veto_cancels_the_order_before_the_open_and_is_followed(tmp_path):
    books, now = T.new_books(), datetime(2026, 12, 30, 23, tzinfo=timezone.utc)
    books["short"].orders.append(Order("X", "2026-12-31", 1.0, 0.0, 100.0))
    T.save({"started": "2026-12-30", "last_session": "2026-12-30", "spy": T.CAPITAL, "decided": {}, "books": books}, tmp_path)
    with pytest.raises(SystemExit):
        T.veto("X", "a feeling", "", now, tmp_path)
    with pytest.raises(SystemExit):
        T.veto("X", "fact", "https://a.b", datetime(2026, 12, 31, 16, tzinfo=timezone.utc), tmp_path)     # already bought
    T.veto("X", "it is being acquired", "https://a.b", now, tmp_path)
    assert not T.load(tmp_path / "state.json")["books"]["short"].orders and "it is being acquired" in (tmp_path / "REPORT.md").read_text()
    days = pd.bdate_range("2026-12-30", periods=30)
    f = pd.DataFrame({"open": np.arange(100.0, 130), "close": np.arange(101.0, 131), "factor": 1.0}, index=days)
    panel = {k: pd.DataFrame({"X": f[k]}) for k in f}
    out = T.follow(pd.read_csv(tmp_path / "vetoes.csv"), panel, f)
    assert out["sessions"][0] == 10 and out["return_pct"][0] == pytest.approx(100 * (111 / 101 - 1), abs=0.01)


def test_the_suffix_asks_for_company_information():
    x = table()
    company = pd.Series(np.arange(1200.0), index=x.index)
    best = T.choose("M3+best", x, company)
    assert set(best.index) == set(x.index[-200:]) and best.is_monotonic_decreasing
    assert T.choose("M3+half", x, None).empty and len(T.choose("M3+sum", x, company)) == 1200


def test_the_daily_message_comes_from_the_ledger(tmp_path):
    books = T.new_books()
    state = {"started": "2026-01-02", "last_session": "2026-01-05", "spy": 1.005 * T.CAPITAL, "decided": {}, "books": books}
    assert "עוד לא התחיל" in T.today(state, tmp_path)
    b = books["short"]
    b.orders.append(Order("X", "2026-01-05", 1.0, 0.0, 100.0))
    b.session("2026-01-05", lambda s: bar(100, 102, 99, 102), FLAT)
    b.orders.append(Order("QQQ", "2026-01-06", 1.0, 0.0, 100.0))
    pd.DataFrame([{"date": "2026-01-05", "trader": 50500.0, "spy": 50250.0, "trader_day_pct": 1.0, "spy_day_pct": 0.5}]).to_csv(tmp_path / "equity.csv", index=False)
    pd.DataFrame([{"book": "short", "symbol": "Y", "exit": "2026-01-05", "return_pct": -3.2, "reason": "stop", "entry": "2026-01-02", "entry_price": 10, "exit_price": 9.7, "shares": 300, "pnl": -98}]).to_csv(tmp_path / "trades.csv", index=False)
    more = T.today(state, tmp_path, [("נסדק 100", [1.02 * T.CAPITAL]), ("מדד עולמי", [])])
    assert "| נסדק 100 | \u200e+2.00% | \u200e+2.00% |" in more and "מדד עולמי" not in more and "נסדק 100" not in T.today(state, tmp_path)
    text = T.today(state, tmp_path)
    assert "+0.50%" in text and "| קנייה | X | קצרות | 100.00$" in text and "מכירה, סטופ | Y" in text and "-3.2%, \u200e-98$" in text and text.index("קנייה") < text.index("מול המדדים") and 'QQQ (נאסד"ק 100)' in text and "1 מ-1 ימים" in text and "שארפ יוצג אחרי 60" in text


def test_the_money_enters_spy_at_the_first_open_and_not_before():
    d = pd.to_datetime(["2026-12-30", "2026-12-31", "2027-01-04"])
    m = T.moves(pd.DataFrame({"open": [100, 110.0, 120], "close": [100, 121.0, 120], "factor": 1.0}, index=d))
    f = T.from_first_open(m.copy(), "2026-12-31")
    assert f.loc[d[1]].prod() == pytest.approx(1.1) and f.loc[d[2]].equals(m.loc[d[2]])


def test_dividends_are_taxed_in_the_fund_and_in_the_stocks():
    d = pd.to_datetime(["2026-12-30", "2026-12-31"])
    m = T.moves(pd.DataFrame({"open": [100, 99.0], "close": [100, 99.0], "factor": [0.99, 1.0], "dividend": [0, 1.0]}, index=d))
    assert m.loc[d[1]].prod() == pytest.approx(0.99 / 0.99 - 0.0015)
