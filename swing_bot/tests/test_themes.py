from datetime import date, datetime, timezone

import pandas as pd
import pytest

from bot import themes as t


def bars(opens, closes=None, start="2027-01-04", volume=1e9):
    i = pd.bdate_range(start, periods=len(opens))
    return pd.DataFrame({"open": opens, "close": closes or opens, "factor": 1.0, "dollar_volume": volume}, index=i, dtype=float)


def idea(symbol="AAA", session="2027-01-05", action="buy", theme="x", months=3, event="2027-01-02"):
    return dict(zip(t.FIELDS, ("2027-01-04T22:00:00+00:00", session, action, symbol, theme, event, "c", "w", "b", str(months), "https://a.com/1 https://b.com/2")))


def test_without_ideas_the_book_is_spy():
    b = t.simulate([], {}, bars([100, 110, 121]), "2027-01-04")
    assert b["days"][-1]["value"] == b["days"][-1]["SPY"] == pytest.approx(12100 * (1 - t.SPY_COST), abs=.01)


def test_a_tenth_is_bought_at_the_open_and_only_the_idea_moves_the_book():
    spy = bars([100] * 4); r = idea(); m = {t.key(r): t.ratios(bars([50, 50, 75, 100]), "2027-01-05")}
    b = t.simulate([r], m, spy, "2027-01-04")
    assert b["days"][-1]["value"] == pytest.approx(b["days"][0]["value"] * (.9 + .2 * (1 - t.STOCK_COST) * (1 - t.SPY_COST)), abs=.02)
    assert not b["closed"] and b["open"][t.key(r)]["until"] == "2027-04-05"


def test_stop_sells_at_the_next_open_not_at_the_close_that_triggered_it():
    r = idea(); m = {t.key(r): t.ratios(bars([50, 50, 34, 30], [50, 50, 34, 40]), "2027-01-05")}
    c = t.simulate([r], m, bars([100] * 4), "2027-01-04")["closed"][0]
    assert (c["reason"], c["left"], c["ratio"]) == ("stop", "2027-01-07", .6)


def test_sale_order_and_time_limit():
    r = idea(); m = {t.key(r): t.ratios(bars([50] * 40), "2027-01-05")}
    c = t.simulate([r, idea(session="2027-01-07", action="sell")], m, bars([100] * 40), "2027-01-04")["closed"][0]
    assert (c["reason"], c["left"]) == ("sold", "2027-01-07")
    r["months"] = "1"
    c = t.simulate([r], m, bars([100] * 40), "2027-01-04")["closed"][0]
    assert (c["reason"], c["left"]) == ("time", "2027-02-05")


def test_a_stock_that_disappears_keeps_its_last_value():
    r = idea(); m = {t.key(r): t.ratios(bars([50, 50, 60]), "2027-01-05")}
    assert t.simulate([r], m, bars([100] * 10), "2027-01-04")["open"][t.key(r)]["ratio"] == 1.2


def test_rules_refuse_what_they_should():
    spy = bars([100] * 40, start="2026-11-10"); rise = [50] * 30 + [51] * 10; heat = [1e8] * 30 + [3e8] * 10; ok = bars(rise, start="2026-11-10", volume=heat); empty = {"open": {}, "days": []}; day = date(2027, 1, 4)
    go = lambda r, ideas=(), b=ok, book=empty: t.check(r, list(ideas), book, b, spy, day)
    assert go(idea()) == []
    assert "two sources" in go(idea() | {"sources": "https://a.com/1 https://www.a.com/2"})[0]
    assert "days ago" in go(idea(event="2026-10-01"))[0] and "days ago" in go(idea(event="2027-02-01"))[0]
    assert "priced in" in go(idea(event="2026-12-20"), b=bars([50] * 35 + [70] * 5, start="2026-11-10", volume=heat))[0]
    assert "volume too low" in go(idea(), b=bars(rise, start="2026-11-10", volume=1e6))[0]
    assert "one new idea" in " ".join(go(idea(), [idea("BBB")]))
    assert "in this theme" in " ".join(go(idea(session="2027-01-09"), [idea(s, theme="x") for s in "BCD"]))
    assert "full" in " ".join(go(idea(session="2027-01-09"), [idea(s, theme=s) for s in "BCDEFGHIJK"]))
    assert go(idea(action="reject", event="2026-12-20"), b=bars([50] * 35 + [70] * 5, start="2026-11-10")) == []


def test_the_order_is_for_an_open_that_has_not_happened(tmp_path, monkeypatch):
    now = datetime(2027, 1, 5, 22, tzinfo=timezone.utc)
    monkeypatch.setattr(t, "fetch", lambda s, a, b: bars([100] * 31 + [100 if s == "SPY" else 101] * 10, start="2026-11-10", volume=[1e8] * 31 + [3e8] * 10))
    args = ["buy", "aaa", "--theme", "x", "--event", "2027-01-04", "--change", "c", "--why", "w", "--breaks", "b", "--months", "3", "--source", "https://a.com", "--source", "https://b.com"]
    assert t.main(args, tmp_path, now) == 0 and t.read(tmp_path / "ideas.csv")[0]["session"] == "2027-01-06"
    assert t.main(args, tmp_path, now) == 1 and len(t.read(tmp_path / "ideas.csv")) == 1
    assert t.main(["note", "quiet day"], tmp_path, now) == 0 and "quiet day" in (tmp_path / "REPORT.md").read_text()


def test_a_quiet_stock_waits_for_volume_and_may_then_be_bought_late():
    spy = bars([100] * 40, start="2026-11-10"); quiet = bars([50] * 40, start="2026-11-10"); empty = {"open": {}, "days": []}
    hot = bars([50] * 30 + [51] * 10, start="2026-11-10", volume=[1e8] * 30 + [3e8] * 10); falling = bars([50] * 30 + [49] * 10, start="2026-11-10", volume=[1e8] * 30 + [3e8] * 10)
    assert "write it as watch" in t.check(idea(), [], empty, quiet, spy, date(2027, 1, 4))[0]
    assert "write it as watch" in t.check(idea(), [], empty, falling, spy, date(2027, 1, 4))[0]
    assert t.check(idea(action="watch"), [], empty, quiet, spy, date(2027, 1, 4)) == []
    late = date(2027, 4, 1)
    assert "days ago" in t.check(idea(), [], empty, hot, spy, late)[0]
    assert t.check(idea(), [idea(action="watch")], empty, hot, spy, late) == []
    assert "days ago" in t.check(idea(), [idea(action="watch")], empty, hot, spy, date(2027, 9, 1))[0]


def test_long_view_shows_distance_and_a_weekly_oscillator():
    down = bars(list(range(1100, 100, -1)), start="2023-01-02")
    assert "-83%" in t.long_view(down) and t.long_view(down).endswith("weekly RSI 0 0 0 0")
    assert "short history" in t.long_view(bars([100] * 200))
