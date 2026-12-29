"""End-to-end runs on an invented market: no network, no look-ahead, safe to repeat."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot import run as runner  # noqa: E402
from bot.company import Facts  # noqa: E402
from bot.prices import FIELDS, Panel  # noqa: E402
from bot.us_calendar import decision_session, is_session, next_session  # noqa: E402

NAMES = [f"S{k:03d}" for k in range(120)]
DAYS = pd.DatetimeIndex([d for d in pd.date_range("2025-01-02", "2027-06-30") if is_session(d.date())])


def invented_market(seed=1):
    r = np.random.default_rng(seed)
    frames = {}
    for s in NAMES + ["SPY"]:
        c = 50 * np.exp(np.cumsum(r.normal(0.001, 0.02, len(DAYS))))
        o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 0.005, len(DAYS)))
        f = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c}, index=DAYS)
        f["factor"], f["split"], f["dividend"], f["dollar_volume"] = 1.0, 1.0, 0.0, 5e7
        frames[s] = f[list(FIELDS)]
    return frames


def invented_facts(session):
    """Company information that changes every week; the first 60 names have good news, the others bad."""
    t = pd.Timestamp(session)
    r = np.random.default_rng(int(t.strftime("%Y%j")))
    end, old = pd.Timestamp("2027-12-31"), t - pd.Timedelta(days=2)
    level = {s: 5 + (k < 60) * r.uniform(0, 1) for k, s in enumerate(NAMES)}
    table = lambda up: pd.DataFrame({"symbol": NAMES, "end": end, "consensus": [level[s] if up else 5.0 for s in NAMES], "recent": [level[s] + 0.01 * up for s in NAMES]})
    return Facts(dict(zip(NAMES, r.integers(-2, 3, len(NAMES)))), {0: table(1), 4: table(0), 12: table(0)}, {0: table(1), 12: table(0)},
                 {old: {s: end for s in NAMES}}, {}, {s: r.uniform(0.8, 1.2) for s in NAMES}, old, {0: old, 4: t - pd.Timedelta(days=30), 12: t - pd.Timedelta(days=86)})


@pytest.fixture
def market(monkeypatch):
    frames = invented_market()

    def load_panel(symbols, start, end, workers=6, benchmark="SPY"):
        cut = {s: f.loc[start:end] for s, f in frames.items()}
        return Panel({s: cut[s] for s in symbols if s in cut}, cut["SPY"].index), cut["SPY"], []

    def lists(before, days):
        sundays = pd.date_range(pd.Timestamp(before) - pd.Timedelta(days=days), pd.Timestamp(before) - pd.Timedelta(days=1), freq="W-SUN")
        return {d: set(np.random.default_rng(int(d.strftime("%Y%j"))).choice(NAMES, 40, replace=False)) for d in sundays}

    monkeypatch.setattr(runner, "load_panel", load_panel)
    monkeypatch.setattr(runner.zacks, "snapshots", lists)
    monkeypatch.setattr(runner.company, "download", invented_facts)
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg["groups"]["random"]["count"] = 5
    return cfg, pd.DataFrame({"symbol": NAMES, "name": NAMES}), frames


def at(day, hour=22):
    return datetime.fromisoformat(f"{day}T{hour:02d}:00").replace(tzinfo=timezone.utc)


def test_orders_are_always_dated_after_the_decision(market, tmp_path):
    cfg, uni, _ = market
    runner.run(at("2026-12-29", 16), tmp_path, cfg, uni)              # first run, Tuesday during trading hours
    d = pd.read_csv(tmp_path / "decisions.csv")
    assert set(d.data_session) == {"2026-12-28"} and set(d.entry_session) == {"2026-12-30"}
    assert not (tmp_path / "equity.csv").exists()                      # nothing is back-filled
    runner.run(at("2027-01-05", 16), tmp_path, cfg, uni)              # Tuesday before the close: too early for the next one
    assert len(pd.read_csv(tmp_path / "decisions.csv")) == len(d)
    state = runner.run(at("2027-01-06", 16), tmp_path, cfg, uni)      # a late run, after Wednesday's open
    assert state["decisions"] == 2 and {o["session"] for b in state["books"] for o in b["orders"]} <= {"2027-01-07"}


def test_same_day_rerun_changes_nothing(market, tmp_path):
    cfg, uni, _ = market
    runner.run(at("2027-01-05"), tmp_path, cfg, uni)
    runner.run(at("2027-01-12"), tmp_path, cfg, uni)
    before = {f.name: f.read_text() for f in tmp_path.iterdir()}
    runner.run(at("2027-01-12", 23), tmp_path, cfg, uni)
    assert before == {f.name: f.read_text() for f in tmp_path.iterdir()}


def test_weekly_and_daily_schedules_give_the_same_account(market, tmp_path):
    cfg, uni, _ = market
    for sub, step in (("weekly", 7), ("daily", 1)):
        (tmp_path / sub).mkdir()
        t = at("2027-01-05")
        while t <= at("2027-06-15"):
            runner.run(t, tmp_path / sub, cfg, uni)
            t += timedelta(days=step)
    a, b = (pd.read_csv(tmp_path / x / "equity.csv") for x in ("weekly", "daily"))
    pd.testing.assert_frame_equal(a, b)                                # includes weeks with a Monday holiday


def test_accounts_add_up_and_books_stay_within_limits(market, tmp_path):
    cfg, uni, frames = market
    t = at("2027-01-05")
    while t <= at("2027-06-08"):
        state = runner.run(t, tmp_path, cfg, uni)
        for b in state["books"]:
            value = b["cash"] + sum(p["shares"] * p["last_close"] for p in b["positions"])
            assert value == pytest.approx(b["equity"]) and b["cash"] > -1e-6
            assert len(b["positions"]) <= cfg["rules"]["slots"]
            assert len({p["symbol"] for p in b["positions"]}) == len(b["positions"])
        t += timedelta(days=7)
    tr = pd.read_csv(tmp_path / "trades.csv")
    dec = pd.read_csv(tmp_path / "decisions.csv")
    assert set(tr.book) == {"dynamic", "company"} and tr.book.value_counts().min() > 5
    for _, x in tr.iterrows():                                         # every trade was announced before its entry
        o = dec[(dec.book == x.book) & (dec.symbol == x.symbol) & (dec.entry_session == x.entry)]
        assert len(o) == 1 and pd.Timestamp(o.decided_at.iloc[0]).tz_localize(None) < pd.Timestamp(x.entry) + pd.Timedelta(hours=14)
        assert x.entry_price == pytest.approx(frames[x.symbol].open[pd.Timestamp(x.entry)], abs=1e-3)
    spy, paid = frames["SPY"], 1 - cfg["costs"]["tiers"][0][1]
    eq = pd.read_csv(tmp_path / "equity.csv")
    assert eq.SPY.iloc[-1] == pytest.approx(cfg["capital"] * paid * spy.close[pd.Timestamp(eq.date.iloc[-1])] / spy.open[pd.Timestamp(dec.entry_session.iloc[0])], abs=0.02)
    text = (tmp_path / "REPORT.md").read_text()
    assert all(x in text for x in ("בוט הסווינג", "התיק הדינמי", "התיק המבוסס מידע", "מה הבוט הדינמי למד השבוע"))


def test_only_lists_published_before_the_decision_are_used():
    d = pd.Timestamp
    lists = {d("2027-01-17"): {"A", "B"}, d("2027-01-24"): {"A", "C"}, d("2027-01-26"): {"Z"}}
    assert runner.zacks.newest(lists, "2027-01-26") == (d("2027-01-24"), {"A", "C"})     # the list dated on the decision day itself is ignored
    assert runner.zacks.newest(lists, "2027-02-10") == (None, set())                     # too old


def test_books_order_their_candidates_as_configured(market, tmp_path):
    cfg, uni, frames = market
    runner.run(at("2027-02-02"), tmp_path, cfg, uni)
    picks = pd.read_csv(tmp_path / "decisions.csv").groupby("book").symbol.apply(list)
    assert all(len(p) == cfg["rules"]["slots"] for p in picks)
    panel, spy, _ = runner.load_panel(NAMES, "2025-10-31", "2027-02-02")
    memory = runner.dynamic.Memory.load(ROOT / "memory.npz", tmp_path / "none.csv")
    lists = lambda day: runner.zacks.newest(runner.zacks.snapshots("2027-02-02", 75), day)[1]
    score, _, _ = runner.dynamic.score(panel, spy, "2027-02-02", lists, memory, 5)
    assert picks["dynamic"] == score.sort_values(ascending=False).index[:15].tolist()
    known = runner.company.score(runner.dynamic.Market(panel, spy, 5), "2027-02-02", invented_facts("2027-02-02"), panel.values["split"])
    assert picks["company"] == known.index[:15].tolist()


def test_without_company_information_nothing_is_bought_or_sold_by_score(market, tmp_path, monkeypatch):
    cfg, uni, _ = market
    cfg["books"]["company"]["keep"] = 20
    runner.run(at("2027-02-02"), tmp_path, cfg, uni)
    runner.run(at("2027-02-09"), tmp_path, cfg, uni)
    monkeypatch.setattr(runner.company, "download", lambda session: None)
    state = runner.run(at("2027-02-16"), tmp_path, cfg, uni)
    book = next(b for b in state["books"] if b["name"] == "company")
    assert state["weeks_without_list"] == 1 and not book["orders"] and book["positions"]
    assert not any(p["exit_reason"] == "rank" for p in book["positions"])


def test_a_stock_that_leaves_the_best_scores_is_sold(market, tmp_path):
    cfg, uni, _ = market
    cfg["books"]["company"]["keep"] = 20                                 # of 120, with new facts every week
    for day in ("2027-02-02", "2027-02-09", "2027-02-16", "2027-02-23"):
        runner.run(at(day), tmp_path, cfg, uni)
    tr = pd.read_csv(tmp_path / "trades.csv")
    assert (tr[tr.book == "company"].reason == "rank").sum() >= 3 and not (tr[tr.book == "dynamic"].reason == "rank").any()


def test_index_with_the_trend_rule_steps_aside_after_a_fall(market, tmp_path):
    cfg, uni, frames = market
    fall = np.where(DAYS >= "2027-02-10", 0.5, 1.0)                      # SPY halves between two decisions
    frames["SPY"] = frames["SPY"].mul(pd.Series(fall, index=DAYS), axis=0).assign(factor=1.0, split=1.0, dividend=0.0)
    for day in ("2027-02-02", "2027-02-09", "2027-02-16", "2027-02-23", "2027-03-02"):
        runner.run(at(day), tmp_path, cfg, uni)
    eq = pd.read_csv(tmp_path / "equity.csv", index_col="date")
    assert eq.SPY_trend["2027-02-16"] < 0.6 * eq.SPY_trend["2027-02-09"]                 # it could not know
    assert eq.SPY_trend["2027-02-17":].nunique() == 1 and eq.SPY["2027-02-17":].nunique() > 5   # in cash from the next open


def test_broken_data_stops_the_run(market, tmp_path, monkeypatch):
    cfg, uni, _ = market
    good = runner.load_panel
    monkeypatch.setattr(runner, "load_panel", lambda *a, **k: (*good(*a, **k)[:2], NAMES[:10]))
    with pytest.raises(RuntimeError):
        runner.run(at("2027-01-05"), tmp_path, cfg, uni)
    assert not (tmp_path / "state.json").exists()


def test_decision_day_with_holidays():
    day = lambda x: str(decision_session(at(x).date()))
    assert day("2027-01-18") == "2027-01-19"                           # Monday holiday
    assert day("2029-12-24") == day("2029-12-28") == "2029-12-24"      # Tuesday holiday
    assert day("2026-12-31") == "2026-12-29"


def test_next_session_is_a_session():
    d = at("2026-12-24").date()
    assert str(next_session(d)) == "2026-12-28"
