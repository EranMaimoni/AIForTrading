"""The bots that learn from the other bots (protocol 42)."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from bot import journal as J
from bot import learners as B
from bot import league as G
from bot import winners as W
from test_winners import BAR, FLAT, wide

EVEN = {k: 0.01 for k in [*B.POOL, "index"]}


def test_a_combination_is_exactly_the_bot_that_it_describes(monkeypatch):
    monkeypatch.setitem(W.QUARTERS, "2027-03", {"MRNA": 300, "OKTA": 200, "PANW": 150})
    for day in (date(2027, 1, 4), date(2027, 4, 5)):
        for above in (True, False):
            x = wide(True, MRNA=0.8)
            x.loc[["SPY", "OKTA"], "above200"] = above
            for markets in ({}, {"2026-12": True}, {"2026-12": False, "2027-03": True}):
                for k in set(B.POOL) & set(W.PLANS):
                    assert B.combination(B.POOL[k], day, x, markets) == pytest.approx(W.plan(k, day, x, markets)[0]), k
    x = wide(False)
    assert B.combination(B.POOL["top3"], date(2027, 1, 4), x, {}) == pytest.approx({"MRNA": 1 / 3, "OKTA": 1 / 3, "DELL": 1 / 3}) and not B.combination(B.POOL["top3_200"], date(2027, 1, 4), x, {"2026-12": False})


def test_what_is_chosen():
    s = EVEN | {"top3_four": 0.03, "index": 0.02, "top3_calm": 0.015}
    assert B.choose("best", s) == {"top3_four": 1} and set(B.choose("three", s)) == {"top3_four", "index", "top3_calm"}
    assert B.choose("parts", s) == {("hold", "none", 4, "target", "none"): 1}
    assert B.choose("parts", EVEN | {"top3_own": 0.02, "top3_gold": 0.025, "top3_bear": 0.03}) == {("own", "month", 1, "equal", "gold"): 1}
    assert sum(B.choose("all", s).values()) == pytest.approx(1) and "index" not in B.choose("all", s)


def test_three_years_of_months_first_from_the_simulation_and_then_from_the_league(tmp_path):
    months = [str(m) for m in pd.period_range("2024-01", "2026-12", freq="M")]
    (tmp_path / "learning.json").write_text(json.dumps({k: dict.fromkeys(months, 0.01) for k in EVEN}))
    assert B.scores(tmp_path, [], 2027) == pytest.approx(EVEN) and B.scores(tmp_path, [], 2028) is None
    days = pd.bdate_range("2026-12-30", "2027-12-31").strftime("%Y-%m-%d")
    e = pd.DataFrame({"date": days, "SPY": 100.0} | {k: 100.0 for k in B.POOL})
    e.loc[e["date"] >= "2027-06-15", "top3_half"] = 200.0
    e.iloc[:-1].to_csv(tmp_path / "equity.csv", index=False)
    got = B.scores(tmp_path, e.iloc[-1:].to_dict("records"), 2028)                  # the last night is not in the file yet
    assert got["top3_half"] == pytest.approx((0.24 + np.log(2)) / 36) and got["index"] == pytest.approx(0.24 / 36)


def test_the_choice_is_kept_until_january(monkeypatch):
    b, memo, x = G.new_books(), {}, wide(True)
    G.decide_plans(b, x, "2027-01-04", "S", memo)
    assert not any(b[k].orders for k in B.RULES) and "learn_best" not in memo["plans"]  # no three years: it waits
    G.decide_plans(b, x, "2027-01-05", "S", memo, None, EVEN | {"top3_half": 0.02})
    w = lambda k: {o.symbol: round(o.weight, 3) for o in b[k].orders}
    assert w("learn_best") == {"MRNA": 0.167, "OKTA": 0.167, "DELL": 0.167} and memo["learned"]["learn_best"] == {"2027": [["top3_half", 1.0]]}
    for k in B.RULES:
        b[k].session("2027-01-05", lambda q: BAR, FLAT)
    x.loc["OKTA", "above200"] = False
    G.decide_plans(b, x, "2027-02-01", "S", json.loads(json.dumps(memo)), None, EVEN | {"top3_gold": 0.05})   # a new leader, the same year; the memo comes from a file
    gone = {p.symbol: p.exit_reason for p in b["learn_best"].positions if p.exit_reason}
    assert gone == {"OKTA": "average"} and not b["learn_best"].orders
    for k in B.RULES:
        for c in b[k].session("2027-02-01", lambda q: BAR, FLAT):
            assert J.why_sell(c)
    why = J.why_buy("learn_best", "MRNA", 1, 3, {}, {}, memo["learned"])
    assert "חצי סנופי" in why and "+765%" in why and "קרן" in J.why_buy("learn_none", "GLD", 1, 3, {}, {}, memo["learned"])
    monkeypatch.setitem(W.LISTS, 2027, {"MRNA": 90, "PANW": 80, "DELL": 70})
    G.decide_plans(b, x, "2028-01-03", "S", memo, None, EVEN | {"top3_gold": 0.05})
    assert memo["learned"]["learn_best"]["2028"] == [["top3_gold", 1.0]]
