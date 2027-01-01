from datetime import date

import numpy as np
import pandas as pd

from bot import ideas as N
from bot import league as G
from bot import rules
from bot import trader as T


def closes(n=800, **last):
    i = pd.bdate_range(end="2026-12-29", periods=n)
    c = pd.DataFrame(100.0, index=i, columns=list(N.FUNDS) + ["SPY", N.VIX])
    c[N.VIX] = 15.0
    for k, v in last.items():
        c.iloc[-1, c.columns.get_loc(N.VIX if k == "VIX" else k)] = v
    return c


def test_the_month_plan_holds_the_last_day_and_the_first_three():
    c, on = closes(SPY=110), lambda d: bool(N.plan("turn", c, date.fromisoformat(d), set()))
    assert on("2026-12-31") and on("2027-01-04") and on("2027-01-05") and on("2027-01-06")
    assert not on("2027-01-07") and not on("2026-12-30")
    c["HYG"] = np.linspace(120, 100, len(c))                  # the credit market weakens
    assert not on("2026-12-31")


def test_calendar_plans():
    c = closes(SPY=90)
    assert N.plan("summer", closes(SPY=110), date(2027, 5, 3), set()) == [] and N.plan("summer", c, date(2027, 5, 3), set()) == ["IEF"] and N.plan("summer", c, date(2027, 11, 1), set()) == []
    c = closes(SPY=110)
    days = [d for d in ("2027-01-25", "2027-01-26", "2027-01-27", "2027-01-28") if N.plan("fomc", c, date.fromisoformat(d), set())]
    assert days == ["2027-01-26", "2027-01-27"] and not N.plan("fomc", closes(SPY=110, VIX=12), date(2027, 1, 27), set())


def test_fear_buys_at_30_and_sells_below_20():
    day, c = date(2026, 12, 30), closes(VIX=31, SPY=85)
    assert N.plan("fear", c, day, set()) == []                # the fear is still rising
    c.iloc[-2, c.columns.get_loc(N.VIX)] = 40
    assert N.plan("fear", c, day, set()) == ["SSO"] and N.plan("fear", c.assign(SPY=100.0), day, set()) == []
    assert N.plan("fear", closes(VIX=25), day, set()) == []
    assert N.plan("fear", closes(VIX=25), day, {"SSO"}) == ["SSO"] and N.plan("fear", closes(VIX=19), day, {"SSO"}) == []


def test_goods_and_countries():
    c = closes()
    c["GLD"], c["SLV"], c["USO"] = np.linspace(50, 100, len(c)), np.linspace(20, 100, len(c)), np.linspace(200, 100, len(c))
    assert N.plan("mix", c, date(2026, 12, 30), set()) == ["GLD"]
    assert N.plan("goods", c, date(2026, 12, 30), set()) == ["SLV", "GLD"]
    back = np.r_[np.full(len(c) - 300, 1.0), np.linspace(0.2, 0.5, 300)]          # fell a lot, and rises again
    c["TUR"], c["EWZ"], c["EIS"], c["EWJ"], c["EWG"] = 100 * back, 120 * np.r_[back[:-300], back[-300:] * 1.1], 100 * np.r_[back[:-300], back[-300:] * 1.3], 100 * np.r_[back[:-300], back[-300:] * 1.5], np.linspace(500, 100, len(c))
    assert N.plan("countries", c, date(2026, 12, 30), set()) == ["TUR", "EWZ", "EIS"]
    assert N.plan("countries", c, date(2026, 12, 30), {"EWJ", "TUR"}) == ["EWJ", "TUR", "EWZ"]


def test_dividends():
    n, v = 253, np.zeros(253)
    frame = lambda x: pd.DataFrame({"UP": x[0], "SAME": x[1], "SOON": x[2], "SPLIT": x[3]})
    d = [v.copy() for _ in range(4)]
    for k, amounts in enumerate(([1, 1, 1, 1.1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1.1])):
        for j, a in zip((10, 73, 136, 199) if k == 2 else (50, 113, 176, 239), amounts):
            d[k][j] = a
    split = np.ones(n), np.ones(n), np.ones(n), np.r_[np.ones(100), 2, np.ones(152)]
    flat = frame([np.full(n, 100.0)] * 4)
    x = N.measure(flat, flat + np.random.default_rng(0).normal(size=(n, 4)), frame(d), frame(split))
    assert abs(x["raise"]["UP"] - 0.1) < 1e-9 and x["raise"].notna().sum() == 1
    assert list(x.index[x["due"]]) == ["SOON"]


def test_statements_are_used_only_when_they_were_known():
    ends = pd.date_range("2024-03-31", periods=11, freq="QE")
    row = lambda s, shares, income: [[s, d, "Quarter", a, b, 100.0] for d, a, b in zip(ends, shares, income)]
    q = pd.DataFrame(row("BACK", [100] * 6 + [98, 96, 94, 92, 90], [5] * 11) + row("TURN", [100] * 11, [-9] * 6 + [4] * 5) + [["BACK", ends[-4], "Year", 0, 0, 0]], columns=["symbol", "date", "period", "shares", "income", "sales"])
    x = N.statements(q, "2026-12-16")                 # the quarter that ended on 30.9 is known after 75 days
    assert abs(x["shares"]["BACK"] - (90 / 98 - 1)) < 1e-9 and np.isnan(x["turned"]["BACK"])
    y = N.statements(q, "2026-12-10")
    assert abs(y["shares"]["BACK"] - (92 / 100 - 1)) < 0.021 and y["shares"]["BACK"] != x["shares"]["BACK"]
    assert abs(x["turned"]["TURN"] - 0.04) < 1e-9


def test_same_month_needs_three_years_and_never_sees_the_month_itself():
    m = pd.period_range("2022-01", "2027-01", freq="M")
    r = pd.DataFrame(0.0, index=m, columns=["A", "B", "NEW"])
    r.loc[[p for p in m if p.month == 1], "A"] = 0.1
    r.loc[pd.Period("2027-01"), "B"] = 9.0
    r.loc[: pd.Period("2024-06"), "NEW"] = np.nan
    s = N.same_month(r, pd.Period("2027-01"))
    assert s["A"] > 0 > s["B"] and np.isnan(s["NEW"])


def test_every_bot_has_a_name_and_rules():
    b = G.new_books()
    n = G.strategies(b)
    assert len(n) == 76 and len(b) == 146 and len({G.label(k) for k in n}) == 76
    for k in n:
        e = rules.explain(k, b[k].rules)
        assert e["idea"] and e["buys"] and e["sells"], k
        assert len(e["uses"]) >= 2, k                         # protocol 26: never one parameter
    assert sum(len(rules.explain(k, b[k].rules)["uses"]) < 3 for k in n) == 4


def test_a_plan_sells_what_it_no_longer_wants_and_january_acts_once():
    from tests.test_league import table
    x, parts = table()
    x["week"] = 1.0
    c = closes(VIX=35, SPY=85)
    c.iloc[-2, c.columns.get_loc(N.VIX)] = 40
    f = pd.DataFrame({"price": 50.0, "atr": 1.0, "traded": True, "money": 1e9}, index=list(N.FUNDS))
    more = {"closes": c, "funds": f, "season": None, "statements": None, "stocks": pd.DataFrame(index=x.index), "young": x.head(0)}
    b, memo = {k: v for k, v in G.new_books(0).items() if k in ("fear", "january")}, {}
    x["year"] = np.linspace(-0.9, 1, len(x))
    G.decide(b, x, parts, "2026-12-30", True, False, more=more, memo=memo)
    assert [o.symbol for o in b["fear"].orders] == ["SSO"] and len(b["january"].orders) == 10 and memo["january"] == "2026"
    b["january"].orders.clear()
    b["fear"].session("2026-12-30", lambda s: {"open": 50, "high": 50, "low": 50, "close": 50, "split": 1, "dividend": 0}, {"overnight": 1, "intraday": 1})
    G.decide(b, x, parts, "2026-12-31", True, True, more=more | {"closes": closes(VIX=15)}, memo=memo)
    assert b["fear"].positions[0].exit_reason == "rank" and not b["january"].orders
