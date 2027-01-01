from datetime import date

import numpy as np
import pandas as pd
import pytest

from bot import journal as J
from bot import league as G
from bot import trader as T
from bot.broker import Order
from bot.company import SIGNALS
from bot.prices import FIELDS, Panel


def market(n=300):
    days = pd.bdate_range(end="2026-12-30", periods=n)
    def one(k):
        c = 50 + 5 * np.sin(np.arange(n) / 9 + k) + np.arange(n) * 0.02
        return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "factor": 1.0, "split": 1.0, "dividend": 0.0, "dollar_volume": 1e8 + k}, index=days)[list(FIELDS)]
    panel = Panel({k: one(i) for i, k in enumerate(["AAA", "BBB", "CCC", "XLU"])}, days)
    return panel, one(7), T.picture(panel)


def night(panel, spy, x, log, books, trades=(), stamp="S", leaving=()):
    parts = pd.DataFrame(np.arange(36.0).reshape(4, 9), index=list(x.index), columns=SIGNALS)
    return {"state": {"books": books, "bills": 4.0}, "log": log, "leaving": set(leaving), "trades": list(trades),
            "market": {"last": date(2026, 12, 30), "entry": "2026-12-31", "panel": panel, "spy": spy, "picture": x, "parts": parts, "stamp": stamp}}


def test_a_purchase_is_written_once_with_its_place_and_its_numbers(tmp_path):
    panel, spy, x = market()
    books = T.new_books()
    books["short"].orders.append(Order("BBB", "2026-12-31", 1.0, 0.001, 50.0, "S"))
    r = night(panel, spy, x, {"short": ["AAA", "BBB", "CCC"]}, books)
    assert J.write(r, tmp_path).startswith("1 purchases") and J.write(r, tmp_path).startswith("0 purchases")
    b, f = J.read("buys", tmp_path).iloc[0], J.read("facts", tmp_path).iloc[0]
    assert (b.place, b.of) == (2, 3) and "מקום 2 מתוך 3" in b.why and "ב-5 ימים" in b.why and "50 מתוך 100" in b.why
    c = panel["close"]["BBB"]
    assert f.ret5 == pytest.approx(c.iloc[-1] / c.iloc[-6] - 1, rel=1e-3) and f.company == 50 and len(J.read("market", tmp_path)) == 1
    assert J.missing(books, tmp_path) == ""
    books["long"].orders.append(Order("AAA", "2026-12-31", 1.0, 0.001, 50.0, "older"))
    assert "long:AAA" in J.missing(books, tmp_path)


def test_a_sale_says_which_level_was_hit_and_what_happened_on_the_way(tmp_path):
    panel, spy, x = market()
    day = [str(d.date()) for d in panel.sessions]
    t = {"book": "short", "symbol": "AAA", "entry": day[-10], "exit": day[-3], "entry_price": 50.0, "exit_price": 47.0, "stop": 47.5, "target": 53.0, "high_close": 50.4, "sessions": 8, "pnl": -5.0, "return_pct": -6.0, "reason": "stop"}
    J.write(night(panel, spy, x, {}, T.new_books(), [t]), tmp_path)
    s = J.read("sells", tmp_path).iloc[0]
    assert "סטופ 47.50 (-5.0% מהקנייה)" in s.why and "נפתחה ב-47.00" in s.why and s.worst_pct <= -6.0 <= s.best_pct
    assert s.spy_pct == pytest.approx(100 * (spy["close"].iloc[-3] / spy["open"].iloc[-10] - 1), rel=1e-3)
    assert len(J.table(tmp_path)) == 1


def test_the_place_that_caused_a_sale_is_kept_until_the_sale(tmp_path):
    panel, spy, x = market()
    books = T.new_books()
    books["long"].orders.append(Order("CCC", str(panel.sessions[-5].date()), 1.0, 0.0, 50.0, "old"))
    flat = {"overnight": 1.0, "intraday": 1.0}
    books["long"].session(str(panel.sessions[-5].date()), lambda q: panel.bar(q, panel.sessions[-5]), flat)
    books["long"].positions[0].exit_reason = "rank"
    r = night(panel, spy, x, {"long": ["AAA"] * 230 + ["CCC"]}, books)
    J.write(r, tmp_path)
    assert J.read("exits", tmp_path).iloc[0].place == 231
    sold = books["long"].session("2026-12-31", lambda q: panel.bar(q, panel.sessions[-1]), flat)
    r = night(panel, spy, x, {}, books, sold)
    r["market"] |= {"last": date(2026, 12, 31), "entry": "2027-01-04"}
    J.write(r, tmp_path)
    assert "ירדה למקום 231 מתוך 231" in J.read("sells", tmp_path).iloc[0].why


def test_every_bot_has_words_for_its_purchases():
    f, m = {k: 1.0 for k in J.NUMBERS}, {k: 0.1 for k in J.MARKET}
    for k in [*T.SLEEVES, *G.new_books()]:
        if not k.startswith("informed-"):
            assert len(J.why_buy(k, "AAA", 1, 9, f, m)) > 10, k
            assert J.why_sell({"book": k, "reason": "rank", "entry_price": 1, "exit_price": 1})
