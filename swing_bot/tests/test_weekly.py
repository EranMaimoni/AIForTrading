import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from bot import trader as T
from bot import weekly as W

GOOD = [f"G{i}" for i in range(5)]
RULE = {"buy": ["above200", "up3"], "keep": ["above200", "up3"], "every": "week", "stop": 30}
ALL = GOOD + [f"T{i}" for i in range(8)]
DAYS = pd.DatetimeIndex(["2026-12-31", "2027-01-04", "2027-01-05", "2027-01-06"])


def picture(**change):
    n = len(ALL)
    x = pd.DataFrame({"price": 50.0, "atr": 1.0, "money": [1e9 * (1 + i % 5) for i in range(n)], "traded": True, "above200": True, "quarter": 1.0, "week": 1.0, "volume10": 1.0, "year": 0.1, "over200": 1.1, "peak": 0.95, "calm": -0.02}, index=ALL)
    for k, v in change.items():
        x.loc[list(v), k] = list(v.values())
    return x


def definition(**change):
    return {"name": "n", "trend": "t", "idea": "i", "against": "a", "breaks": "b", "rule": RULE, "lessons": [{"lesson": "l", "used": "u"}] * 2, "subject": "s", "months": 6, "stocks": {k: f"why {k}" for k in GOOD}, "built_on": ["scan"],
            "sources": ["https://a.com/1", "https://a.com/2", "https://b.com/3"]} | change


class Panel:
    symbols = ALL

    def __init__(self, n, price):
        self.sessions, self.price = DAYS[:n], price

    def bar(self, q, t):
        p = self.price(q, str(t.date()))
        return {"open": 50.0 if str(t.date()) == "2027-01-04" else p, "high": p, "low": p, "close": p, "split": 1.0, "dividend": 0.0}


def market(n, x=None, price=lambda q, t: 55.0 if q in GOOD else 50.0, entry=None):
    spy = pd.DataFrame({"open": 100.0, "close": [100.0, 101, 102, 103][:n], "factor": 1.0}, index=DAYS[:n])
    return {"last": DAYS[n - 1].date(), "entry": entry or ["2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07"][n - 1], "panel": Panel(n, price), "spy": spy, "picture": picture() if x is None else x, "stamp": "s", "on_time": True}


def notes(skip=()):
    return [{"at": f"2026-12-{28 + min(i, 3)}T22:00Z", "stage": k, "subject": "s", "found": "f", "next": "n", "sources": [f"https://{c}{i % 3}.com/{i}" for c in "ab"]} for i, k in enumerate(W.STAGES) if k not in skip]


def start(tmp_path, monkeypatch, **change):
    (tmp_path / "research.json").write_text(json.dumps(notes()))
    monkeypatch.setattr(W, "pictures", lambda symbols, last, market=None: (market["picture"] if market else picture(), None))
    return W.add(definition(**change), datetime(2027, 1, 2, tzinfo=timezone.utc), tmp_path)


def test_a_definition_is_checked_before_it_is_locked():
    ok = lambda d, known=(), x=None, n=None: W.problems(d, list(known), picture() if x is None else x, date(2027, 1, 6), notes() if n is None else n)
    assert ok(definition()) == []
    assert ok(definition(against="")) and ok(definition(rule="guess")) and ok(definition(rule=RULE | {"buy": ["above200"]})) and ok(definition(rule=RULE | {"stop": 90})) and ok(definition(lessons=[])) and ok(definition(months=24)) and ok(definition(built_on=[]))
    assert ok(definition(stocks={"G0": "one"})) and ok(definition(sources=["https://a.com/1", "https://www.a.com/2", "https://a.com/3"]))
    assert any("too small" in p for p in ok(definition(), x=picture(money={"G1": 1e6}))) and any("no prices" in p for p in ok(definition(stocks={k: "w" for k in GOOD[:4] + ["ZZZ"]})))
    assert any("against" in p for p in ok(definition(), n=notes(["against"]))) and ok(definition(subject="other")) and ok(definition(), n=[])
    assert any("nights" in p for p in ok(definition(), n=[z | {"at": "2026-12-31T22:00Z"} for z in notes()]))
    old = definition() | {"added": "2026-12-26T00:00Z"}
    assert any("too much like" in p for p in ok(definition(), [old]))
    other = definition(stocks={f"T{i}": "w" for i in range(5)})
    assert ok(other, [old]) == [] and any("already has" in p for p in ok(other, [old | {"added": "2027-01-02T00:00Z"}]))


def test_the_bot_and_its_twin_start_together_and_a_night_is_played_once(tmp_path, monkeypatch):
    d = start(tmp_path, monkeypatch)
    assert d["id"] == "week-001" and d["session"] == "2027-01-04"
    v = W.run(market(1), tmp_path)["week-001"]
    assert [o.symbol for o in v["bot"].orders] == GOOD and len({o.symbol for o in v["twin"].orders}) == 5 and not {o.symbol for o in v["twin"].orders} & set(GOOD)
    W.run(market(1), tmp_path)
    W.run(market(3), tmp_path)
    v = W.run(market(3), tmp_path)["week-001"]
    e = pd.read_csv(tmp_path / "equity.csv")
    assert list(e["date"]) == ["2027-01-04", "2027-01-05"] and len(v["bot"].positions) == 5
    assert 1.095 < e["value"].iloc[-1] / 5e4 < 1.1 and abs(e["twin"].iloc[-1] / 5e4 - 1) < 0.005
    assert e["spy"].iloc[0] == pytest.approx(5e4 * 1.01)                          # the night before the first open belongs to nobody
    p = W.page(tmp_path)
    assert p["bots"][0]["held"][0][5].startswith("why G0") and p["score"]["ahead"] == 1 and "הבוטים השבועיים" in W.today(tmp_path)
    json.dumps(p)


def test_a_fall_of_thirty_percent_sells_and_is_not_bought_again(tmp_path, monkeypatch):
    start(tmp_path, monkeypatch)
    fall = lambda q, t: 30.0 if q == "G2" else 50.0
    W.run(market(1), tmp_path)
    v = W.run(market(2, price=fall), tmp_path)["week-001"]
    assert [p.symbol for p in v["bot"].positions if p.exit_reason == "stop"] == ["G2"]
    v = W.run(market(4, price=fall), tmp_path)["week-001"]
    assert len(v["bot"].positions) == 4 and not v["bot"].orders and W.page(tmp_path)["bots"][0]["closed"][0][4] == T.WHY["stop"]


def test_the_rule_is_put_together_from_the_conditions_of_the_league(tmp_path, monkeypatch):
    x = picture(over200={"G0": 0.9}, quarter={"G1": -1.0}, volume10={"G2": 2.0, "G0": 3.0}, peak={"G4": 0.5})
    who = lambda *names: [q for q in GOOD if W.holds(names, x.loc[q])]
    assert who("above200", "up3") == ["G2", "G3", "G4"] and who("volume") == ["G0", "G2"] and who("high") == GOOD[:4] and who("calm", "up12", "week") == GOOD and who("dip") == []
    start(tmp_path, monkeypatch)
    v = W.run(market(1, x), tmp_path)["week-001"]
    assert [o.symbol for o in v["bot"].orders] == ["G2", "G3", "G4"]
    buys, sells = W.said(RULE)
    assert "ממוצע 200" in buys and "30%" in sells and all(k in W.lessons.CONDITIONS for k in W.MENU)


def test_at_the_end_everything_is_sold_and_the_bot_stops(tmp_path, monkeypatch):
    start(tmp_path, monkeypatch)
    W.run(market(1), tmp_path)
    s = json.loads((tmp_path / "state.json").read_text())
    s["week-001"]["end"] = "2027-01-05"
    (tmp_path / "state.json").write_text(json.dumps(s))
    v = W.run(market(2), tmp_path)["week-001"]
    assert all(p.exit_reason == "time" for p in v["bot"].positions)
    v = W.run(market(3), tmp_path)["week-001"]
    assert v["done"] and not v["bot"].positions and len(W.csv(tmp_path / "trades.csv")) == 10


def test_twins_look_alike():
    x = picture(quarter={"T3": 5.0})
    a = W.alike(GOOD[:2], x, set())
    assert len(set(a.values())) == 2 and not set(a.values()) & set(GOOD[:2])
    assert np.isclose(x["money"][a["G0"]], x["money"]["G0"])


def test_the_research_changes_a_running_bot_and_its_twin(tmp_path, monkeypatch):
    start(tmp_path, monkeypatch)
    v = W.run(market(1), tmp_path)["week-001"]
    gone, now = v["pairs"]["G1"], datetime(2027, 1, 4, 23, tzinfo=timezone.utc)
    say = lambda **c: W.change({"bot": "week-001", "why": "w", "source": "https://a.com/9"} | c, now, tmp_path)
    for bad in ({"action": "drop", "symbol": "T0"}, {"action": "add", "symbol": "G0"}, {"action": "drop", "symbol": "G1", "source": ""}, {"action": "sell"}, {"bot": "week-009", "action": "close"}):
        with pytest.raises(ValueError):
            say(**bad)
    new = next(q for q in ALL if q not in {*v["pairs"], *v["pairs"].values()})
    assert say(action="drop", symbol="G1")["session"] == "2027-01-05" and say(action="add", symbol=new)["action"] == "add"
    W.run(market(2), tmp_path)
    v = W.run(market(3), tmp_path)["week-001"]
    assert {p.symbol for p in v["bot"].positions} == {*GOOD, new} - {"G1"} and gone not in v["twin"].held() and len(v["twin"].positions) == 5
    t = W.csv(tmp_path / "trades.csv")
    assert set(t["reason"]) == {"idea"} and W.page(tmp_path)["bots"][0]["stocks"][new] == "w"
    now = datetime(2027, 1, 5, 23, tzinfo=timezone.utc)
    say(action="close")
    v = W.run(market(3) | {"last": DAYS[2].date()}, tmp_path)["week-001"]
    W.load(tmp_path)
    s = json.loads((tmp_path / "state.json").read_text()); s["week-001"]["decided"] = None; (tmp_path / "state.json").write_text(json.dumps(s))
    v = W.run(market(3), tmp_path)["week-001"]
    assert all(p.exit_reason == "idea" for p in v["bot"].positions) and W.run(market(4), tmp_path)["week-001"]["done"]


def test_a_night_of_research_is_kept_and_counted(tmp_path):
    now = datetime(2027, 1, 4, 23, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        W.research({"stage": "scan", "subject": "s", "found": "f", "next": "n", "sources": ["a book"]}, now, tmp_path)
    W.research({"stage": "scan", "subject": "s", "found": "f", "next": "n", "sources": ["https://a.com/1"]}, now, tmp_path)
    assert "1 מתוך 6" in W.progress(tmp_path, now.date()) and "עוד לא התחיל" in W.progress(tmp_path, date(2027, 3, 1))
