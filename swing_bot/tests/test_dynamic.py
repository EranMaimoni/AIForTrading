"""The dynamic strategy: no look-ahead, learns each week once, and follows the periods that look like today."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot import dynamic  # noqa: E402
from bot.dynamic import COLUMNS, SIGNALS, Memory  # noqa: E402
from bot.prices import FIELDS, Panel  # noqa: E402
from bot.us_calendar import is_session  # noqa: E402

DAYS = pd.DatetimeIndex([d for d in pd.date_range("2025-10-01", "2027-03-31") if is_session(d.date())])
NAMES = [f"S{k:03d}" for k in range(150)]


def market(seed=3):
    r = np.random.default_rng(seed)
    frames = {}
    for s in ["SPY"] + NAMES:
        c = 40 * np.exp(np.cumsum(r.normal(0.0005, 0.018, len(DAYS))))
        o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 0.006, len(DAYS)))
        f = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c}, index=DAYS)
        f["factor"], f["split"], f["dividend"], f["dollar_volume"] = 1.0, 1.0, 0.0, r.lognormal(18, 0.4, len(DAYS))
        frames[s] = f[list(FIELDS)]
    spy = frames.pop("SPY")
    return Panel(frames, DAYS), spy


def listed(day):
    return set(NAMES[:20])


@pytest.fixture(scope="module")
def memory():
    return Memory.load(ROOT / "memory.npz", ROOT / "does-not-exist.csv")


def test_signals_by_hand():
    panel, spy = market()
    m = dynamic.Market(panel, spy, 5)
    t = m.row("2027-02-16")
    who = m.universe(t)
    x = pd.DataFrame(m.signals(t, who, listed(None)), index=m.symbols[who], columns=SIGNALS)
    c, o = panel["close"].iloc[: t + 1], panel["open"].iloc[: t + 1]
    r = c.pct_change()
    expected = {"mom": c.iloc[-22] / c.iloc[-253] - 1, "high52": c.iloc[-1] / panel["high"].iloc[t - 251 : t + 1].max(), "rev5": -(c.iloc[-1] / c.iloc[-6]),
                "calm": -r.tail(63).std(), "nolottery": -r.tail(21).apply(lambda q: q.nlargest(5).mean()), "day_rev": -np.log(c / o).tail(21).sum(),
                "lowbeta": -r.tail(252).apply(lambda q: q.cov(spy["close"].pct_change()))}
    for name, e in expected.items():
        assert (x[name] - (e.rank(pct=True) - 0.5)[x.index]).abs().max() < 1e-9, name


def test_the_future_changes_nothing(memory):
    (panel, spy), (panel2, spy2) = market(), market()
    k = DAYS.get_loc(pd.Timestamp("2027-02-16")) + 1
    for f in FIELDS:
        panel2.values[f][k:] = 999.0
    spy2.iloc[k:] = 777.0
    a, new_a, info_a = dynamic.score(panel, spy, "2027-02-16", listed, memory, 5)
    b, new_b, info_b = dynamic.score(panel2, spy2, "2027-02-16", listed, memory, 5)
    pd.testing.assert_series_equal(a, b)
    assert info_a == info_b and pd.DataFrame(new_a).equals(pd.DataFrame(new_b))


def test_each_week_is_learned_once_and_only_when_its_outcome_is_known(memory, tmp_path):
    panel, spy = market()
    known, last = memory, int(memory.table["session"].iloc[-1])
    for day in ("2027-02-16", "2027-02-23", "2027-03-02"):
        _, new, _ = dynamic.score(panel, spy, day, listed, known, 5)
        for row in new:
            made = pd.Timestamp(str(row["session"]))
            assert row["session"] > last and DAYS.get_loc(pd.Timestamp(day)) - DAYS.get_loc(made) >= dynamic.HORIZON
            last = row["session"]
        pd.DataFrame(new).to_csv(tmp_path / "m.csv", mode="a", header=not (tmp_path / "m.csv").exists(), index=False)
        known = Memory.load(ROOT / "memory.npz", tmp_path / "m.csv")
        assert len(new) >= 1 and not known.table["session"].duplicated().any()


def test_weights_follow_the_periods_that_look_like_today():
    """In rising markets one signal works, in falling markets the opposite one does."""
    r = np.random.default_rng(0)
    rows = []
    for k in range(400):
        trend = r.normal()
        x = r.uniform(-0.5, 0.5, (300, len(SIGNALS)))
        y = np.sign(trend) * 0.3 * x[:, SIGNALS.index("mom")] + r.normal(0, 0.3, 300)
        day = (pd.Timestamp("2015-01-06") + pd.Timedelta(weeks=k)).strftime("%Y-%m-%d")
        rows.append(Memory.row(day, np.array([trend, r.normal(), r.normal()]), x, y))
    m = Memory(pd.DataFrame(rows, columns=COLUMNS))
    up, _ = m.weights(np.array([1.5, 0.0, 0.0]), [])
    down, _ = m.weights(np.array([-1.5, 0.0, 0.0]), [])
    k = SIGNALS.index("mom")
    assert up[k] > 0.15 and down[k] < -0.15 and np.abs(np.delete(up, k)).max() < 0.05


def test_too_little_data_gives_no_score(memory):
    panel, spy = market()
    score, new, info = dynamic.score(panel, spy, "2026-03-03", listed, memory, 5)
    assert score.empty and new == [] and info is None
