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
from bot.prices import FIELDS, Panel  # noqa: E402
from bot.us_calendar import decision_session, is_session, next_session  # noqa: E402

NAMES = [f"S{k:02d}" for k in range(60)]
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
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg["groups"]["random"]["count"], cfg["groups"]["signal"]["count"] = 5, 3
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
    main = tr[tr.book == "main"]
    assert len(main) > 5
    for _, x in main.iterrows():                                       # every trade was announced before its entry
        o = dec[(dec.book == "main") & (dec.symbol == x.symbol) & (dec.entry_session == x.entry)]
        assert len(o) == 1 and pd.Timestamp(o.decided_at.iloc[0]).tz_localize(None) < pd.Timestamp(x.entry) + pd.Timedelta(hours=14)
        assert x.entry_price == pytest.approx(frames[x.symbol].open[pd.Timestamp(x.entry)], abs=1e-3)
    start = state["benchmark"]["start"]
    spy = frames["SPY"]
    eq = pd.read_csv(tmp_path / "equity.csv")
    assert eq.SPY.iloc[-1] == pytest.approx(cfg["capital"] * spy.close[pd.Timestamp(eq.date.iloc[-1])] / spy.open[pd.Timestamp(start)], abs=0.02)
    assert "בוט הסווינג" in (tmp_path / "REPORT.md").read_text()


def test_streaks_use_only_lists_published_before_the_decision():
    d = pd.Timestamp
    lists = {d("2027-01-10"): {"A", "B"}, d("2027-01-17"): {"A", "B", "C"}, d("2027-01-24"): {"A", "C"}, d("2027-01-26"): {"Z"}}
    snap, s = runner.zacks.streaks(lists, "2027-01-26", 8)             # the list dated on the decision day itself is ignored
    assert snap == d("2027-01-24") and s == {"A": 3, "C": 2}
    assert runner.zacks.streaks(lists, "2027-02-10", 8) == (None, {})  # too old


def test_books_order_their_candidates_as_configured(market, tmp_path):
    cfg, uni, frames = market
    now = at("2027-02-02")
    runner.run(now, tmp_path, cfg, uni)
    _, streak = runner.zacks.streaks(runner.zacks.snapshots("2027-02-02", 60), "2027-02-02", cfg["streak_weeks"])
    picks = pd.read_csv(tmp_path / "decisions.csv").groupby("book").symbol.apply(list)
    assert all(len(p) == cfg["rules"]["slots"] and set(p) <= set(streak) for p in picks)
    assert min(streak[s] for s in picks["bold"]) >= max(streak[s] for s in streak if s not in picks["bold"])
    vol = {s: np.log(frames[s].close.loc[:"2027-02-02"]).diff().tail(63).std() for s in streak}
    assert max(vol[s] for s in picks["main"]) <= min(vol[s] for s in streak if s not in picks["main"])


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
