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
    assert memo["winners"] == "2027" and W.warning(memo, date(2028, 1, 3)) and not W.warning(memo, date(2027, 3, 31))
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


def wide(above, **vol):
    x = picture(above)
    x.loc["IEF"] = x.loc["GLD"] = x.loc["SPY"]
    x["calm"] = [-vol.get(q, 0.2) / 252 ** 0.5 for q in x.index]
    return x


def test_every_plan_has_its_own_shares_and_moves_only_what_changed():
    b, memo, x = books(), {}, wide(True, MRNA=0.8)
    G.decide_plans(b, x, "2027-01-04", "S", memo)
    w = lambda k: {o.symbol: round(o.weight, 3) for o in b[k].orders}
    assert w("top1_own") == {"MRNA": 1} and w("top3_half") == {"MRNA": 0.167, "OKTA": 0.167, "DELL": 0.167} and w("top3_four") == {"MRNA": 0.083, "OKTA": 0.083, "DELL": 0.083}
    assert w("top3_gold") == {"MRNA": 0.167, "OKTA": 0.167, "DELL": 0.167, "IEF": 0.25, "GLD": 0.25} and w("top3_target") == {"MRNA": 0.167, "OKTA": 0.333, "DELL": 0.333}
    for k in W.PLANS:
        b[k].session("2027-01-04", lambda q: BAR, FLAT)
    size = lambda k: {p.symbol: round(p.shares * 50 / b[k].equity, 2) for p in b[k].positions}
    assert size("top3_gold") == {"MRNA": 0.17, "OKTA": 0.17, "DELL": 0.17, "IEF": 0.25, "GLD": 0.25}
    y = wide(True, MRNA=0.4)
    y.loc[["OKTA", "SPY"], "above200"] = False
    G.decide_plans(b, y, "2027-02-01", "S", memo)
    gone = lambda k: {p.symbol: p.exit_reason for p in b[k].positions if p.exit_reason}
    assert gone("top3_half") == {"OKTA": "average"} == gone("top3_four") and not b["top3_half"].orders and not gone("top1_own")
    assert gone("top3_target") == {"MRNA": "resize", "OKTA": "average"} and w("top3_target") == {"MRNA": 0.333}
    assert set(gone("top3_bear").values()) == {"market"} and len(gone("top3_bear")) == 3 and w("top3_bear") == {"IEF": 1}
    for k in W.PLANS:
        for c in b[k].session("2027-02-01", lambda q: BAR, FLAT):
            assert J.why_sell(c)
    assert size("top3_target") == {"DELL": 0.33, "MRNA": 0.33} and size("top3_bear") == {"IEF": 1.0}
    before = len(b["top3_bear"].orders)
    G.decide_plans(b, x, "2027-02-10", "S", memo)
    assert len(b["top3_bear"].orders) == before                                   # the same month: nothing


def test_four_starts_wait_for_their_lists_and_add_up_the_same_stock(monkeypatch):
    b, memo, x = books(), {}, wide(True)
    k = b["top3_four"]
    G.decide_plans(b, x, "2027-01-04", "S", memo)
    k.session("2027-01-04", lambda q: BAR, FLAT)
    assert W.quarters(date(2027, 3, 31)) == ["2026-12"] and W.quarters(date(2027, 4, 1)) == ["2026-12", "2027-03"] and W.quarters(date(2028, 1, 3)) == ["2027-03", "2027-06", "2027-09", "2027-12"]
    assert "2027-03" in W.warning({"winners": "2027"}, date(2027, 4, 1)) and not W.warning({"winners": "2027"}, date(2027, 3, 31))
    G.decide_plans(b, x, "2027-04-01", "S", memo)
    assert not k.orders
    monkeypatch.setitem(W.QUARTERS, "2027-03", {"MRNA": 300, "NEXT": 200, "PANW": 150})
    G.decide_plans(b, x, "2027-04-02", "S", memo)
    assert {o.symbol: round(o.weight, 3) for o in k.orders} == {"MRNA": 0.167, "NEXT": 0.083, "PANW": 0.083} and [p.symbol for p in k.positions if p.exit_reason] == ["MRNA"]
    assert "2027-03" in J.why_buy("top3_four", "NEXT", 1, 3, {}, {}) and not W.warning({"winners": "2027"}, date(2027, 4, 2))


def test_a_list_that_starts_in_a_weak_market_waits_its_whole_year(monkeypatch):
    b, memo, weak, x = books(), {}, wide(True, MRNA=0.8), wide(True, MRNA=0.8)
    weak.loc["SPY", "above200"] = False
    careful = ("top3_four_200", "top3_calm")
    G.decide_plans(b, weak, "2027-01-04", "S", memo)
    assert memo["markets"] == {"2026-12": False} and not any(b[k].orders for k in careful) and len(b["top3_four"].orders) == 3
    G.decide_plans(b, x, "2027-02-01", "S", memo)                                  # the market is back: the list still waits
    assert not any(b[k].orders for k in careful) and memo["markets"] == {"2026-12": False}
    G.decide_plans(b, x, "2027-04-01", "S", memo)                                  # the market of the quarter is kept before its list is written
    assert memo["markets"]["2027-03"]
    monkeypatch.setitem(W.QUARTERS, "2027-03", {"MRNA": 300, "OKTA": 200, "PANW": 150})
    G.decide_plans(b, weak, "2027-04-05", "S", memo)
    w = lambda k: {o.symbol: round(o.weight, 3) for o in b[k].orders}
    assert w("top3_four_200") == {"MRNA": 0.083, "OKTA": 0.083, "PANW": 0.083} and w("top3_calm") == {"MRNA": 0.042, "OKTA": 0.083, "PANW": 0.083}
    assert all("2027-03" in J.why_buy(k, "PANW", 1, 3, {}, {}) or "2026" in J.why_buy(k, "PANW", 1, 3, {}, {}) for k in careful)
