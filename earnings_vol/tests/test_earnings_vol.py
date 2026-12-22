from types import SimpleNamespace as Q

import numpy as np
import pandas as pd
import pytest

from earnings_vol.backtest import add_sessions, run
from earnings_vol.strategy import (Config, implied_earnings_move, implied_total_vol,
                                   select_fly, size, straddle_value)
from earnings_vol.synthetic import generate


@pytest.fixture(scope="module")
def data():
    return generate(premium=1.3, tickers=12, end="2023-06-30", seed=1)


def test_iv_round_trip():
    assert implied_total_vol(straddle_value(103, 100, 0.12), 103, 100) == pytest.approx(0.12)
    assert implied_total_vol(1.0, 110, 100) is None  # below intrinsic


def test_event_move_recovered_from_two_expiries():
    w = lambda t: 0.4 ** 2 * t / 365 + 0.08 ** 2
    assert implied_earnings_move(w(4), 4, w(32), 32) == pytest.approx(0.08)


def test_entry_is_before_release_and_exit_after():
    s = pd.bdate_range("2024-01-01", "2024-01-31")
    ev = pd.DataFrame(dict(ticker=["A", "B"], timing=["BMO", "AMC"], move=0.0,
                           announce_date=pd.to_datetime(["2024-01-08", "2024-01-05"])))
    out = add_sessions(ev, s)
    assert list(out.entry) == [pd.Timestamp("2024-01-05")] * 2
    assert list(out.exit) == [pd.Timestamp("2024-01-08")] * 2


def test_unknown_timing_is_rejected():
    ev = pd.DataFrame(dict(ticker=["A"], timing=[None], move=0.0,
                           announce_date=pd.to_datetime(["2024-01-08"])))
    with pytest.raises(ValueError):
        add_sessions(ev, pd.bdate_range("2024-01-01", "2024-01-31"))


def test_size_respects_every_cap():
    c = Config()
    assert size(500, 1e6, 100_000, 6000, c) == 2      # 1% of equity
    assert size(500, 1e6, 100_000, 600, c) == 1       # daily budget
    assert size(500, 20, 100_000, 6000, c) == 1       # 5% of volume
    assert size(5000, 1e6, 100_000, 6000, c) == 0


def test_losses_are_bounded(data):
    _, trades, _ = run(*data)
    assert len(trades) > 10
    # Closing costs on exit can push slightly past the expiry maximum loss.
    assert (trades.pnl >= -1.15 * trades.max_loss).all()
    assert (trades.groupby("entry").max_loss.sum() <= 0.06 * 200_000).all()


def test_no_lookahead(data):
    ev, qt, s = data
    cut = pd.Timestamp("2022-12-30")
    _, base, _ = run(ev, qt, s)
    ev2, qt2 = ev.copy(), qt.copy()
    ev2.loc[ev2.announce_date > cut, "move"] = 0.5
    late = qt2.date > cut + pd.Timedelta(days=5)
    qt2.loc[late, ["bid", "ask"]] *= 3
    _, alt, _ = run(ev2, qt2, s)
    pd.testing.assert_frame_equal(base[base.entry <= cut], alt[alt.entry <= cut])
    # An event's own move must not affect its own selection.
    e = base.iloc[0]
    ev3 = ev.copy()
    ev3.loc[(ev3.ticker == e.ticker) & (ev3.announce_date == e.entry), "move"] = 9.0
    _, own, _ = run(ev3, qt, s)
    assert own.iloc[0].contracts == e.contracts and own.iloc[0].pnl == e.pnl


def test_unmarkable_exit_is_booked_as_max_loss(data):
    ev, qt, s = data
    _, base, _ = run(ev, qt, s)
    t = base.iloc[0]
    _, alt, _ = run(ev, qt[~((qt.ticker == t.ticker) & (qt.date == t.exit))], s)
    assert alt.iloc[0].assumed_max_loss
    assert alt.iloc[0].pnl == pytest.approx(-alt.iloc[0].max_loss)


def test_cheap_event_vol_is_skipped():
    q = lambda p: Q(bid=p * .99, ask=p * 1.01, volume=1000)
    day = pd.Timestamp("2024-01-05")
    chains = {}
    for d in (7, 35):
        v = straddle_value(100, 100, np.sqrt(.3 ** 2 * d / 365 + .05 ** 2)) / 2
        chains[day + pd.Timedelta(days=d)] = {("C", 100.): q(v), ("P", 100.): q(v),
                                              ("C", 105.): q(1), ("P", 95.): q(1)}
    assert select_fly(day, 100., chains, [.08] * 8, Config())[1] == "not_rich"
    assert select_fly(day, 100., chains, [.03] * 8, Config())[0].call_wing == 105
    assert select_fly(day, 100., chains, [.03] * 7, Config())[1] == "history"


def test_no_edge_when_options_are_fairly_priced():
    _, trades, _ = run(*generate(premium=1.0, tickers=60, seed=3))
    assert len(trades) > 100
    assert (trades.pnl / trades.max_loss).mean() < 0
