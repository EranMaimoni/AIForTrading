from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from bot import league as G
from bot import news as W
from bot import trader as T

NOW, ENTRY = datetime(2026, 12, 30, 23, tzinfo=timezone.utc), "2026-12-31"


def order(q):
    return T.Order(q, ENTRY, 1.0, 0.001, 50.0, "x")


def test_the_twins_draw_the_same_stocks_and_only_strategies_are_named_so():
    from tests.test_league import table
    x, parts = table()
    b, memo = G.new_books(), {}
    G.decide(b, x, parts, "2026-01-05", True, True, 7, memo=memo)
    for k in range(35):
        assert [o.symbol for o in b[f"random-{k:02d}"].orders] == [o.symbol for o in b[f"informed-{k:02d}"].orders] and b[f"random-{k:02d}"].rules == b[f"informed-{k:02d}"].rules
    assert len(memo["draw"]) == 35 and len(W.readers(b)) == 35 and len(G.strategies(b)) == 73


def test_only_facts_about_the_company_itself_are_shown():
    n = lambda title, pub="Reuters", about=("AAA",), day=20: {"title": title, "publisher": pub, "relatedTickers": list(about), "link": "https://a.b", "providerPublishTime": datetime(2026, 12, day, tzinfo=timezone.utc).timestamp()}
    news = [n("AAA to be acquired by BBB"), n("AAA cuts full-year guidance", day=22), n("AAA is a great stock"), n("AAA to acquire DDD"), n("AAA closes fund"), n("AAA insider sold shares, merger ahead"), n("AAA under investigation", "Zacks"), n("BBB faces a lawsuit", about=("BBB",)), n("AAA recall", day=1),
            n("Five deals: merger mania", about=("AAA", "B", "C", "D"))]
    assert [h["title"] for h in W.chosen("AAA", news, datetime(2026, 12, 5, tzinfo=timezone.utc))] == ["AAA cuts full-year guidance", "AAA to be acquired by BBB"]


def test_an_event_stops_only_a_bot_that_may_still_hold_the_stock():
    when = "2027-02-15"
    assert not W.skips(10, "event", ENTRY, when) and W.skips(60, "event", ENTRY, when) and W.skips(0, "event", ENTRY, when)
    assert W.skips(10, "deal", ENTRY) and not W.skips(0, "event", ENTRY, "2026-12-01")


@pytest.fixture
def places(tmp_path):
    main, league = tmp_path / "trader", tmp_path / "league"
    main.mkdir(), league.mkdir()
    m = {"started": "x", "last_session": "2026-12-30", "spy": 5e4, "decided": {}, "books": T.new_books()}
    m["books"]["long"].orders = [order("AAA"), order("ZZZ")]
    T.save(m, main)
    s = {"started": "x", "last_session": "2026-12-30", "spy": 5e4, "daily": None, "weekly": None, "trades": {}, "memo": {"draw": {"informed-00": ["AAA", "UNREAD", "BBB", "CCC"], "informed-01": ["AAA", "CCC"]}}, "books": G.new_books(4)}
    for k in ("random-00", "informed-00", "random-01", "informed-01", "dip-long"):
        s["books"][k].orders = [order("AAA")]
    s["books"]["informed-01"].orders.append(order("BBB"))
    s["books"]["random-01"].orders += [order("BBB"), order("CCC")]
    s["books"]["informed-00"].orders.append(order("CCC"))
    G.save(s, league)
    return {"folder": tmp_path / "news", "trader": main, "league": league}


def test_a_fact_moves_only_the_bots_with_news_and_the_twin_takes_the_next_clean_stock(places):
    text = W.look(NOW, ask=lambda q, since: [{"day": "2026-12-20", "publisher": "Reuters", "title": f"{q} probe", "link": "https://a.b"}] if q == "AAA" else [], **places)
    assert text.startswith(f"4 stocks wait for the open of {ENTRY}") and "AAA MAIN (3)" in text and "(one search each): ZZZ" in text
    with pytest.raises(SystemExit):
        W.verdict("QQQQ", "deal", "fact", "https://a.b", "", NOW, **places)
    with pytest.raises(SystemExit):
        W.verdict("AAA", "deal", "a feeling", "", "", NOW, **places)
    W.verdict("AAA", "deal", "it is being acquired", "1", "", NOW, **places)
    assert W.verdicts_of(places["folder"])["source"].iloc[0] == "https://a.b"
    m, s = T.load(places["trader"] / "state.json"), G.load(places["league"] / "state.json")
    held = lambda k: [o.symbol for o in s["books"][k].orders]
    assert [o.symbol for o in m["books"]["long"].orders] == ["ZZZ"] and (places["trader"] / "vetoes.csv").exists()
    assert held("informed-00") == ["CCC", "BBB"] and held("informed-01") == ["BBB", "CCC"]       # never the one that was not read
    assert held("random-00") == held("dip-long") == ["AAA"]                                      # no news for them
    assert W.apply(NOW, **places) == []
    after = datetime(2026, 12, 31, 16, tzinfo=timezone.utc)                                       # the open has passed
    with pytest.raises(SystemExit):
        W.verdict("CCC", "deal", "fact", "https://a.b", "", after, **places)
    assert W.summary(places["folder"], places["league"])["facts"] == 1 and "4 מניות" in W.today(places["folder"], places["league"])


def test_a_fact_is_measured_against_the_clean_stocks_of_the_same_night(places):
    W.look(NOW, ask=lambda q, since: [], **places)
    W.verdict("AAA", "setback", "fact", "https://a.b", "", NOW, **places)
    d = pd.bdate_range("2026-12-29", periods=5)
    c = pd.DataFrame({"AAA": [10, 10, 9, 8, 5], "BBB": 10.0, "CCC": [10, 10, 11, 12, 12], "ZZZ": 10.0}, index=d, dtype=float)
    panel = {"open": pd.DataFrame(10.0, index=d, columns=c.columns), "close": c, "factor": c * 0 + 1}
    r = W.follow(panel, places["folder"]).iloc[0]
    assert r["return_pct"] == -50 and r["others_pct"] == pytest.approx(20 / 3, abs=0.01) and r["sessions"] == 3


def test_the_second_look_asks_only_for_what_is_new_and_still_works_before_the_open(places):
    asked, morning = {}, datetime(2026, 12, 31, 13, 50, tzinfo=timezone.utc)
    ask = lambda q, since: asked.update({q: since}) or ([{"day": "2026-12-31", "publisher": "Reuters", "title": "fraud", "link": "https://a.b"}] if q == "BBB" else [])
    assert W.look(morning, ask=ask, new=True, **places).startswith("NOT READY")
    W.look(NOW, ask=lambda q, since: [], **places)
    text = W.look(morning, ask=ask, new=True, **places)
    assert set(asked) == {"AAA", "BBB", "CCC", "ZZZ"} and set(asked.values()) == {NOW} and "BBB (1)" in text
    assert W.verdict("BBB", "doubt", "fact", "1", "", morning, **places)[0]["bot"] == "informed-01"
    assert "nothing waits" in W.look(datetime(2026, 12, 31, 16, tzinfo=timezone.utc), new=True, **places)      # the open has passed
