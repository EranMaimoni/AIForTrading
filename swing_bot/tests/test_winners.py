from datetime import date

import pandas as pd

from bot import journal as J
from bot import league as G
from bot import trader as T
from bot import winners as W


def picture(above):
    return pd.DataFrame({"price": 50.0, "atr": 1.0, "money": 1e9, "above200": above}, index=[*W.LISTS[2026], "NEXT", "SPY"])


def books():
    return {k: b for k, b in G.new_books(0).items() if k in W.BOTS}


BAR = {"open": 50, "high": 51, "low": 20, "close": 50, "split": 1, "dividend": 0}
FLAT = {"overnight": 1, "intraday": 1}


def test_the_year_is_decided_once_and_the_average_stops_only_its_own_bot():
    b, memo, log = books(), {}, {}
    G.decide_year(b, picture(False), "2027-01-04", "S", memo, log)
    assert [o.symbol for o in b["top5"].orders] == list(W.LISTS[2026]) and [o.symbol for o in b["top3"].orders] == ["MRNA", "OKTA", "DELL"] and not b["top5_200"].orders
    assert "765" in J.why_buy("top3", "MRNA", 1, 3, {}, {}) and memo["winners"] == "2027"
    G.decide_year(b, picture(True), "2027-01-05", "S", memo, log)
    assert len(b["top5"].orders) == 5 and not b["top5_200"].orders
    for x in b.values():
        x.session("2027-01-04", lambda q: BAR, FLAT)
    assert len(b["top5"].positions) == 5 and not b["top5"].orders                 # a low of 20 does not sell: no stop
    shares = [p.shares * 50 / b["top3"].equity for p in b["top3"].positions]
    assert all(0.32 < s < 0.34 for s in shares)


def test_a_new_year_waits_for_its_list_and_keeps_a_stock_that_won_again(monkeypatch):
    b, memo = books(), {}
    G.decide_year(b, picture(True), "2027-01-04", "S", memo)
    b["top3"].session("2027-01-04", lambda q: BAR, FLAT)
    G.decide_year(b, picture(True), "2028-01-03", "S", memo)
    assert memo["winners"] == "2027" and W.warning(memo, date(2028, 1, 3)) and not W.warning(memo, date(2027, 12, 31))
    monkeypatch.setitem(W.LISTS, 2027, {"DELL": 90, "NEXT": 80, "SPY": 70})
    G.decide_year(b, picture(True), "2028-01-04", "S", memo)
    assert sorted(p.symbol for p in b["top3"].positions if p.exit_reason) == ["MRNA", "OKTA"] and [o.symbol for o in b["top3"].orders] == ["NEXT", "SPY"]
    assert "נגמרה השנה" in J.why_sell({"book": "top3", "reason": "rank", "entry_price": 1, "exit_price": 1})


def test_a_bot_that_joins_later_begins_with_what_the_index_has_done(tmp_path):
    s = {"spy": 49664.0, "last_session": "2026-12-31", "books": {k: b for k, b in G.new_books().items() if k not in W.BOTS}}
    pd.DataFrame({"date": ["2026-12-31"], "SPY": [49664.0], "dip-short": [50000.0]}).to_csv(tmp_path / "equity.csv", index=False)
    assert G.join(s, tmp_path) == list(W.BOTS) and G.join(s, tmp_path) == []
    e = pd.read_csv(tmp_path / "equity.csv")
    assert list(e.columns)[-len(W.BOTS):] == list(W.BOTS) and e["top3"][0] == 49664.0 == s["books"]["top3"].equity


def test_the_monthly_bot_leaves_below_the_average_of_the_stock_and_comes_back():
    b, memo, x = books(), {}, picture(True)
    G.decide_month(b, x, "2027-01-04", "S", memo)
    k = b["top3_own"]
    assert [o.symbol for o in k.orders] == ["MRNA", "OKTA", "DELL"] and not b["top3"].orders
    k.session("2027-01-04", lambda q: BAR, FLAT)
    x.loc["OKTA", "above200"] = False
    G.decide_month(b, x, "2027-01-20", "S", memo)
    assert not any(p.exit_reason for p in k.positions)                            # the same month: nothing
    G.decide_month(b, x.drop("DELL"), "2027-02-01", "S", memo)                    # no price of DELL tonight: it stays
    assert {p.symbol: p.exit_reason for p in k.positions} == {"MRNA": "", "OKTA": "average", "DELL": ""} and not k.orders
    sold = k.session("2027-02-01", lambda q: BAR, FLAT)
    assert [c["symbol"] for c in sold] == ["OKTA"] and "ממוצע 200" in J.why_sell(sold[0])
    x.loc["OKTA", "above200"] = True
    G.decide_month(b, x, "2027-03-01", "S", memo)
    assert [o.symbol for o in k.orders] == ["OKTA"]
    k.session("2027-03-01", lambda q: BAR, FLAT)
    assert len(k.positions) == 3
