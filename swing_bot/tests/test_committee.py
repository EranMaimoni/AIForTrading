import json

import pytest

from bot import committee as c


def form(role="valuer", vote="buy", **k):
    return {"role": role, "vote": vote, "beats_spy": .5, "bear": [.5, .3], "base": [1.4, .5], "bull": [2.0, .2], "reason": "r", "against": "a", "breaks": "b", "sources": ["https://a.com/1", "https://b.com/2"]} | k


def five(*votes, **k):
    return [form(r, v) for r, v in zip(c.ROLES, votes)]


def test_majority_and_no_majority():
    assert c.decide(five("buy", "buy", "buy", "reject", "reject"))[0] == "buy"
    assert c.decide(five("reject", "watch", "reject", "buy", "reject"))[0] == "reject"
    assert c.decide(five("buy", "buy", "watch", "reject", "reject"))[0] == "watch"


def test_only_the_accountant_can_stop_a_purchase():
    v = five("watch", "buy", "buy", "buy", "buy")
    v[1]["veto"] = True
    assert c.decide(v)[0] == "buy"
    v[0]["veto"] = True
    assert c.decide(v) == ("watch", "veto of the accountant")
    v = five("reject", "reject", "reject", "buy", "buy"); v[0]["veto"] = True
    assert c.decide(v)[0] == "reject"


def test_pooled_scenarios_are_not_moved_by_one_extreme_analyst():
    v = five(*["buy"] * 5); v[0]["bull"] = [50.0, .2]
    p = c.pooled(v)
    assert p["bull"] == (2.0, pytest.approx(.2)) and sum(q for _, q in p.values()) == pytest.approx(1)


def test_forms_are_checked():
    assert c.problems(form(), "valuer") == []
    for k in (dict(vote="maybe"), dict(beats_spy=1.2), dict(bull=[1.1, .2]), dict(base=[1.4, .9]), dict(bear=None), dict(reason=" "), dict(sources=["https://a.com/1"]), dict(role="skeptic")):
        assert c.problems(form(**k), "valuer"), k


def test_a_missing_vote_stops_the_count(tmp_path):
    for v in five(*["buy"] * 5)[:4]:
        (tmp_path / f"{v['role']}.json").write_text(json.dumps(v))
    with pytest.raises(SystemExit, match="expectations"):
        c.load(tmp_path)


def test_the_sheets_never_enter_the_repository():
    from datetime import datetime, timezone
    with pytest.raises(SystemExit, match="outside"):
        c.brief("AAA", datetime.now(timezone.utc), c.analyst.STATE / "x")


def test_the_report_says_when_a_majority_was_stopped(tmp_path):
    c.append_csv(tmp_path / "votes.csv", [{"decided_at": "2026-12-30T12:00:00", "session": "2026-12-30", "symbol": "AAA", "role": r, "vote": v, "beats_spy": .5, "veto": False, "decision": "watch"} for r, v in zip(c.ROLES, ("watch", "buy", "buy", "buy", "watch"))])
    t = c.analyst.ballots(tmp_path)
    assert "עצרו אותה" in t and t.count("| קנייה |") == 3 and c.analyst.ballots(tmp_path / "none") == ""


def test_seven_members_need_four_votes():
    v = five("buy", "buy", "buy", "watch", "watch", "watch", "reject")
    assert len(v) == 7 and c.decide(v)[0] == "watch"
    v[5]["vote"] = "buy"
    assert c.decide(v)[0] == "buy"


def test_the_technician_needs_no_sources_but_the_others_do():
    assert c.problems(form("technical", sources=[]), "technical") == [] and c.problems(form("skeptic", sources=[]), "skeptic")


def test_the_blind_chart_hides_the_price_and_the_dates_and_survives_a_split():
    import pandas as pd
    days = pd.bdate_range("2023-01-02", periods=1100)
    true = pd.Series([50 * 1.0005 ** i for i in range(1100)], index=days)
    raw = true.where(days >= days[900], true * 10)                    # 10 for 1: the traded price falls tenfold
    bars = pd.DataFrame({k: raw for k in ("open", "high", "low", "close")} | {"factor": true / raw, "dollar_volume": 1e9}, index=days)
    text, t = c.blind(bars, bars)
    assert t["close"].iloc[-1] == 100 and t["close"].pct_change().abs().max() < .002 and list(t.index[[0, -1]]) == [-1100, -1]
    assert "20" + "26" not in text and "against the index: 21 days +0%" in text and "RSI 14: daily 100" in text


def test_every_member_has_a_sheet_and_the_social_analyst_sees_no_valuation():
    assert set(c.SEES) | {"technical"} == set(c.ROLES) and c.SEES["social"] == ("chart",)
