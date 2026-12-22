from types import SimpleNamespace as Q

import pandas as pd
import pytest

from earnings_vol.real import BASE, candidates, exit_quote, option_value, parity_spot, portfolio

D0, D1 = pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-10")
E1, E2 = pd.Timestamp("2024-01-26"), pd.Timestamp("2024-02-09")


def chain(day, spot, jump, strikes, vol=0.4):
    out = {}
    for e in (E1, E2):
        tv = (vol ** 2 * (e - day).days / 365 + jump ** 2) ** 0.5
        out[e] = {}
        for k in strikes:
            for r in "CP":
                v = option_value(r, spot, k, tv)
                out[e][r, float(k)] = Q(bid=max(v - .02, 0), ask=v + .02, volume=1e9)
    return out


def test_parity_spot():
    assert parity_spot(chain(D0, 103.3, .05, range(60, 150, 5))[E1]) == pytest.approx(103.3)


def test_missing_exit_strike_is_modelled_close_to_truth():
    full = chain(D1, 130, 0, range(60, 200, 5))
    cut = {e: {k: q for k, q in c.items() if k[1] != 100} for e, c in full.items()}
    got, modelled = exit_quote(cut, E1, D1, "C", 100.0, 130)
    want = full[E1]["C", 100.0]
    assert modelled and got.ask == pytest.approx(want.ask, abs=.05)
    # Whole expiry missing: use the other expiry's volatility.
    got, modelled = exit_quote({E2: full[E2]}, E1, D1, "C", 135.0, 130)
    assert modelled and got.ask == pytest.approx(full[E1]["C", 135.0].ask, abs=.05)


def make(exit_spot, exit_strikes=range(40, 200, 5)):
    ev = pd.DataFrame([dict(sym="A", ann=D0, entry=D0, exit=D1)])
    mv = pd.DataFrame(dict(sym="A", ann=pd.date_range("2022-01-01", periods=8, freq="QS"), move=.05))
    return candidates(ev, mv, {("A", D0): chain(D0, 100, .10, range(60, 145, 5))},
                      {("A", D1): chain(D1, exit_spot, 0, exit_strikes)}, BASE)[0]


def test_quiet_event_wins_and_gap_loses_even_with_strikes_gone():
    assert make(100).pnl[0] > 0
    gap = make(140, range(110, 200, 5))
    assert gap.modelled_legs[0] >= 2 and gap.r[0] == pytest.approx(-1, abs=.25)


def test_portfolio_books_at_exit():
    c = make(100)
    eq, n = portfolio(c, pd.bdate_range("2024-01-05", "2024-01-12"), BASE)
    assert n == 1 and eq[pd.Timestamp("2024-01-09")] == 100_000 and eq[D1] > 100_000
