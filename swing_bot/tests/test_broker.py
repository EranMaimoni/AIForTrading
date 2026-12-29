"""The paper broker must reproduce the backtest engine trade for trade, and handle corporate actions like a real account."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
from bot.broker import Book, Order, Rules  # noqa: E402

REASON = {"stop": 1, "target": 2, "time": 3, "delisted": 5}


def market(days=260, names=30, seed=0):
    r = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(r.normal(0.0005, 0.03, (days, names)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(r.normal(0, 0.01, (days, names)))
    high = np.maximum(open_, close) * np.exp(np.abs(r.normal(0, 0.01, (days, names))))
    low = np.minimum(open_, close) * np.exp(-np.abs(r.normal(0, 0.01, (days, names))))
    valid = r.random((days, names)) > 0.01
    valid[150:, 3] = False
    f = lambda x: x.astype(np.float32)
    return f(open_), f(high), f(low), f(close), f(close * 0.03), valid, r


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("stop,target,trail", [(3, 6, 0), (5, 10, 5), (3, 0, 5), (0, 0, 0)])
def test_same_trades_as_backtest_engine(seed, stop, target, trail):
    from engine2 import books

    O, H, L, C, A, valid, r = market(seed=seed)
    T, N = O.shape
    score = np.where((r.random((T, N)) < 0.3) & valid, r.random((T, N)), np.nan).astype(np.float32)
    decision = np.arange(T) % 5 == 0
    cost = np.full((T, N), 0.001, np.float32)
    eq, _, ti, te, tx, tr, tw, n = books(
        O, H, L, C, A, valid, np.zeros((T, N), bool), np.zeros(N), cost, score, decision, 0, T, 8,
        float(stop), float(target), float(trail), 40, 0.0, 1.0, 99, np.zeros(T), 1.0, 1e4, 0, np.array([1]), 2000)

    book = Book("t", 1e4, Rules(8, stop, target, trail, 40, 1.0))
    name = lambda i: f"S{i:02d}"
    day = lambda t: f"{t:05d}"
    trades, equity = [], []
    for t in range(T):
        def bar(sym, t=t):
            i = int(sym[1:])
            if not valid[t, i]:
                return None
            return dict(open=float(O[t, i]), high=float(H[t, i]), low=float(L[t, i]), close=float(C[t, i]), split=1.0, dividend=0.0)
        trades += book.process(day(t), bar)
        equity.append(book.equity)
        if decision[t] and t + 1 < T:
            book.maintain(lambda s, t=t: float(A[t, int(s[1:])]) if valid[t, int(s[1:])] else None)
            ranked = sorted((i for i in range(N) if score[t, i] == score[t, i] and name(i) not in book.held()), key=lambda i: -score[t, i])
            for i in ranked[: book.free_slots()]:
                book.orders.append(Order(name(i), day(t + 1), float(A[t, i]), float(cost[t, i]), float(C[t, i])))

    closed = [k for k in range(n[0]) if tw[0, k] != 6]
    assert len(closed) > 30 and len(trades) == len(closed)
    mine = sorted((x["symbol"], int(x["entry"]), int(x["exit"]), REASON[x["reason"]]) for x in trades)
    theirs = sorted((name(ti[0, k]), int(te[0, k]), int(tx[0, k]), int(tw[0, k])) for k in closed)
    assert mine == theirs
    assert np.allclose(equity, eq[0], rtol=1e-5)


def one(rules=Rules(1, 2, 4, 0, 50, 0.0)):
    b = Book("t", 1000.0, rules)
    b.orders.append(Order("X", "d1", atr=5.0, cost=0.0, ref_price=100.0))
    return b


def bar(o, h, l, c, split=1.0, dividend=0.0):
    return lambda s: dict(open=o, high=h, low=l, close=c, split=split, dividend=dividend)


def test_split_keeps_value_and_scales_orders():
    b = one()
    b.process("d1", bar(100, 101, 99, 100))
    b.process("d2", bar(50, 51, 49, 50, split=2.0))
    p = b.positions[0]
    assert b.equity == pytest.approx(1000) and p.shares == 20 and p.stop == 45 and p.target == 60 and p.entry_price == 50


def test_dividend_is_paid_in_cash_and_does_not_trigger_the_stop():
    b = one()
    b.process("d1", bar(100, 101, 99, 100))
    b.process("d2", bar(89, 89, 89, 89, dividend=11.0))      # only the dividend moved the price; stop was 90
    assert b.positions and b.cash == pytest.approx(110) and b.equity == pytest.approx(1000)
    t = b.process("d3", bar(80, 80, 80, 80))
    assert t[0]["reason"] == "stop" and t[0]["pnl"] == pytest.approx(-90) and t[0]["dividends"] == 110


def test_order_waits_for_its_session_and_expires():
    b = one()
    assert b.process("d0", bar(100, 100, 100, 100)) == [] and not b.positions and b.orders
    b.process("d1", lambda s: None)                          # halted on the entry day: the order is dropped
    assert not b.positions and not b.orders


def test_state_round_trip():
    b = one()
    b.process("d1", bar(100, 101, 99, 100))
    c = Book.from_dict(b.to_dict())
    assert c == b


def test_costs_and_commission():
    b = Book("t", 1000.0, Rules(1, 2, 4, 0, 50, 1.0))
    b.orders.append(Order("X", "d1", atr=5.0, cost=0.01, ref_price=100.0))
    b.process("d1", bar(100, 100, 100, 100))
    t = b.process("d2", bar(80, 80, 80, 80))[0]
    v = 999 / 1.01
    assert b.cash == pytest.approx(v * 0.8 * 0.99 - 1) and t["pnl"] == pytest.approx(b.cash - 1000, abs=0.01)
