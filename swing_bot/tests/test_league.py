import json
from datetime import date

import numpy as np
import pandas as pd

from bot import league as G
from bot import trader as T
from bot.company import SIGNALS


def table(n=1100):
    r = np.random.default_rng(1)
    x = pd.DataFrame({k: r.normal(size=n) for k in ("week", "quarter", "year", "over200", "peak", "calm")}, index=[f"S{k}" for k in range(n)])
    x["peak"] = r.uniform(0.3, 1, n)
    x = x.assign(price=50.0, traded=True, bars=253, atr=1.0, money=np.arange(n, 0, -1) * 1e6, above200=True, rsi2=50.0, day=0.04, top20=True, top60=True, volume1=r.uniform(1, 5, n), volume10=r.uniform(1, 3, n))
    f = pd.DataFrame({c: x[c].iloc[0] for c in x}, index=list(T.FUNDS))
    f["year"] = 0.2
    f["quarter"], f["week"] = np.linspace(0.1, 1, len(f)), np.linspace(-1, -0.1, len(f))
    return pd.concat([x, f]), pd.DataFrame(r.normal(size=(n, 9)), index=x.index, columns=SIGNALS)


def more(x):
    r, z = np.random.default_rng(2), x.index
    extra = pd.DataFrame({"night": r.normal(size=len(z)), "still": 0.1, "updays": r.normal(size=len(z)), "raise": 0.1, "due": True, "paid": 1.0}, index=z)
    return {"closes": None, "funds": None, "season": pd.Series(1.0, index=z), "statements": pd.DataFrame({"shares": -0.1, "turned": 0.2}, index=z), "stocks": extra, "young": x.head(20)}


def closes():
    c = pd.DataFrame(100.0, index=pd.bdate_range(end="2026-12-29", periods=800), columns=[*G.N.FUNDS, "SPY", G.N.VIX])
    return c.assign(**{G.N.VIX: 15.0})


def test_there_are_seventy_strategies_and_seventy_random_bots():
    b = G.new_books()
    assert len(G.strategies(b)) == 89 and len(b) == 159 and len({G.label(k) for k in G.strategies(b)}) == 89


def test_every_bot_finds_something_and_stocks_and_funds_do_not_mix():
    x, parts = table()
    b = G.new_books()
    G.decide(b, x, parts, "2026-01-05", True, True, 7)
    for k, v in b.items():
        if k in G.IDEAS:
            continue                                         # tests/test_ideas.py
        names = {o.symbol for o in v.orders}
        assert names and len(names) == len(v.orders) <= v.rules.slots, k
        assert (names <= set(T.FUNDS)) if k in G.FUND_BOTS else not names & set(T.FUNDS), k
    assert {o.symbol for o in b["crypto"].orders} == {"IBIT", "ETHA"}


def test_random_bots_differ_and_repeat_with_the_same_day():
    x, parts = table()
    a, b = G.new_books(), G.new_books()
    G.decide(a, x, parts, "2026-01-05", True, True, 7)
    G.decide(b, x, parts, "2026-01-05", True, True, 7)
    pick = lambda s, k: [o.symbol for o in s[k].orders]
    assert pick(a, "random-01") == pick(b, "random-01") != pick(a, "random-02")


def test_between_the_weekly_decisions_only_the_quick_price_bots_act():
    x, parts = table()
    b = G.new_books()
    G.decide(b, x, None, "2026-01-05", True, False, 7, memo={"good": list(x.index)})
    acted = {k for k in G.strategies(b) if b[k].orders}
    assert acted == {f"{w}-short" for w, v in G.WAYS.items() if not v[2]} | {"funds_dip"} and "burst-short" in acted


def test_the_new_score_bots_fill_their_places():
    x, parts = table()
    x["year"] -= 0.5
    b = G.new_books(0)
    funds = pd.DataFrame({"price": 50.0, "atr": 1.0, "traded": True, "money": 1e9}, index=list(G.N.FUNDS))
    b = {k: v for k, v in b.items() if k in G.N.SCORES}
    G.decide(b, x, parts, "2027-01-05", True, True, more=more(x) | {"closes": closes(), "funds": funds}, memo={})
    assert {k for k in b if len(b[k].orders) != 10} == {"january"}
    assert not {o.symbol for v in b.values() for o in v.orders} & set(T.FUNDS)


def test_no_stock_is_bought_without_the_other_checks():
    x, parts = table()
    b, memo = {"year-medium": G.new_books(0)["year-medium"]}, {}
    G.decide(b, x, parts, "2026-01-05", True, True, memo=memo)
    good, bought = set(memo["good"]), {o.symbol for o in b["year-medium"].orders}
    assert 480 <= len(good) <= 520 and len(bought) == 10 and bought <= good
    assert bought == set(x.loc[sorted(good), "year"].nlargest(10).index)
    x["above200"] = False
    c = {"year-medium": G.new_books(0)["year-medium"]}
    G.decide(c, x, parts, "2026-01-05", True, True, memo={})
    assert not c["year-medium"].orders
    G.decide(c, x.assign(above200=True), None, "2026-01-05", True, True, memo={})
    assert not c["year-medium"].orders                       # no information yet: it waits


def test_a_night_is_played_once_and_the_report_renders(tmp_path, monkeypatch):
    x, parts = table()
    days = pd.DatetimeIndex(["2026-12-29", "2026-12-30", "2026-12-31"])
    class Panel:
        sessions, symbols = days, list(x.index) + list(G.N.FUNDS)
        def bar(self, s, t):
            return {"open": 50.0, "high": 50.5, "low": 49.5, "close": 50.2, "split": 1.0, "dividend": 0.0}
    spy = pd.DataFrame({"open": [100, 101, 102.0], "close": [100, 102, 103.0], "factor": 1.0}, index=days)
    panel = Panel()
    m = {"last": date(2026, 12, 29), "entry": "2026-12-30", "panel": panel, "spy": spy, "picture": x, "parts": parts, "stamp": "", "on_time": True}
    monkeypatch.setattr(G, "load_panel", lambda *a: (panel, spy, []))
    monkeypatch.setattr(G, "fetch", lambda *a: None)
    monkeypatch.setattr(G, "gather", lambda *a: more(x) | {"closes": closes(), "funds": pd.DataFrame({"price": 50.0, "atr": 1.0, "traded": True, "money": 1e9}, index=list(G.N.FUNDS))})
    monkeypatch.setattr(G.T, "picture", lambda f: x.iloc[:3].set_axis(["SPY", "IEF", "GLD"]))
    G.run(m, tmp_path)
    m |= {"last": date(2026, 12, 31), "entry": "2027-01-04", "parts": None}
    G.run(m, tmp_path)
    again = G.run(m, tmp_path)
    e = pd.read_csv(tmp_path / "equity.csv")
    assert list(e["date"]) == ["2026-12-30", "2026-12-31"] and len(e.columns) == 161
    assert abs(again["spy"] - 50000 * 103 / 101) < 1 and again["weekly"] == "2026-12-29"
    text = (tmp_path / "REPORT.md").read_text()
    assert text.count("\n| ") > 70 and "האקראי הטוב ביותר" in text and "S&P 500" in G.today(again, tmp_path)
    json.loads((tmp_path / "state.json").read_text())
