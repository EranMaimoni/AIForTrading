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
    f["quarter"], f["week"] = np.linspace(0.1, 1, len(f)), np.linspace(-1, -0.1, len(f))
    return pd.concat([x, f]), pd.DataFrame(r.normal(size=(n, 9)), index=x.index, columns=SIGNALS)


def test_there_are_fifty_strategies_and_fifty_random_bots():
    b = G.new_books()
    assert len(G.strategies(b)) == 50 and len(b) == 100 and len({G.label(k) for k in G.strategies(b)}) == 50


def test_every_bot_finds_something_and_stocks_and_funds_do_not_mix():
    x, parts = table()
    b = G.new_books()
    G.decide(b, x, parts, "2026-01-05", True, True, 7)
    for k, v in b.items():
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
    G.decide(b, x, None, "2026-01-05", True, False, 7)
    acted = {k for k in G.strategies(b) if b[k].orders}
    assert acted == {f"{w}-short" for w, v in G.WAYS.items() if not v[2]} | {"funds_dip"}


def test_a_night_is_played_once_and_the_report_renders(tmp_path):
    x, parts = table()
    days = pd.DatetimeIndex(["2026-12-29", "2026-12-30", "2026-12-31"])
    class Panel:
        sessions = days
        def bar(self, s, t):
            return {"open": 50.0, "high": 50.5, "low": 49.5, "close": 50.2, "split": 1.0, "dividend": 0.0}
    spy = pd.DataFrame({"open": [100, 101, 102.0], "close": [100, 102, 103.0], "factor": 1.0}, index=days)
    panel = Panel()
    m = {"last": date(2026, 12, 29), "entry": "2026-12-30", "panel": panel, "spy": spy, "picture": x, "parts": parts, "stamp": "", "on_time": True}
    G.run(m, tmp_path)
    m |= {"last": date(2026, 12, 31), "entry": "2027-01-04", "parts": None}
    G.run(m, tmp_path)
    again = G.run(m, tmp_path)
    e = pd.read_csv(tmp_path / "equity.csv")
    assert list(e["date"]) == ["2026-12-30", "2026-12-31"] and len(e.columns) == 102
    assert abs(again["spy"] - 51500) < 1 and again["weekly"] == "2026-12-29"
    text = (tmp_path / "REPORT.md").read_text()
    assert text.count("\n| ") > 50 and "האקראי הטוב ביותר" in text and "S&P 500" in G.today(again, tmp_path)
    json.loads((tmp_path / "state.json").read_text())
