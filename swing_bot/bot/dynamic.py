"""The dynamic strategy: every week it learns again, from the past weeks whose market looked most like today.

1. Thirteen signals are measured for the 1000 most traded stocks and turned into ranks.
2. What whole groups of stocks share is removed from the signals and from the outcomes, so the
   model learns about single stocks and not about "everything technological went up together".
3. Every past week is remembered as a small table of sums: `memory.npz` holds 1996-2026, and each new
   week is added to `memory.csv` in the state directory once its outcome (20 sessions) is known.
4. The weights come from the quarter of those weeks that was most similar to today in market trend,
   volatility and spread between stocks. Nothing in them is chosen by hand.

Everything uses information up to and including the close of the decision session. The same calculation
was tested on 1999-2026 (research/rounds*.py); PROTOCOL.md has the results, including the failures.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .prices import Panel
from .us_calendar import decision_session

SIGNALS = ("mom", "resmom", "high52", "rev5", "rev21", "calm", "nolottery", "news", "attention", "lowbeta", "strong_buy", "day_mom", "day_rev")
STATE = ("trend", "volatility", "spread")
TOP = 1000               # most traded stocks
BARS = 253               # history needed by the signals
HORIZON = 20             # sessions until the outcome of a week is known
GROUPS = 10              # statistical groups whose common movement is removed
RIDGE = 0.01
NEAREST = 0.25           # share of the past weeks the weights are learned from
MIN_NEAREST = 48
MIN_STOCKS = 100

_UPPER = np.triu_indices(len(SIGNALS))
COLUMNS = ["session", "n", *STATE, *[f"xx{a}_{b}" for a, b in zip(*_UPPER)], *[f"xy{k}" for k in range(len(SIGNALS))]]


def _rank(x: np.ndarray) -> np.ndarray:
    """Percentile rank inside the week, centred on zero."""
    return pd.Series(x).rank(pct=True).to_numpy() - 0.5


def _clean(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """What is left of `x` after a regression on `base`."""
    q, _ = np.linalg.qr(base)
    return x - q @ (q.T @ x)


class Market:
    """Total-return prices of the scan, with SPY next to them."""

    def __init__(self, panel: Panel, spy: pd.DataFrame, min_price: float):
        v, k = panel.values, panel.values["factor"]
        self.sessions, self.symbols, self.min_price = panel.sessions, np.array(panel.symbols), min_price
        self.open, self.high, self.close = v["open"] * k, v["high"] * k, v["close"] * k
        self.quoted, self.volume = v["close"], v["dollar_volume"]
        self.traded = np.isfinite(self.close)
        self.last = pd.DataFrame(self.close).ffill().to_numpy()
        self.spy = (spy["close"] * spy["factor"]).reindex(panel.sessions).to_numpy()

    def row(self, session) -> int:
        """Position of the last session up to `session`; -1 if the data starts later."""
        return int(self.sessions.searchsorted(pd.Timestamp(session), side="right")) - 1

    def universe(self, t: int) -> np.ndarray:
        """Columns of the most traded stocks at the close of session t."""
        ok = np.flatnonzero(self.traded[t] & (self.quoted[t] >= self.min_price) & (self.traded[: t + 1].sum(0) >= BARS))
        size = np.array([np.median(self.volume[: t + 1, i][self.traded[: t + 1, i]][-20:]) for i in ok])
        return ok[pd.Series(size).rank(ascending=False).to_numpy() <= TOP] if len(ok) else ok

    def signals(self, t: int, who: np.ndarray, strong: set[str]) -> np.ndarray:
        """[stock x signal] as ranks; higher is better according to the economic story of each signal."""
        out = np.empty((len(who), len(SIGNALS)))
        for row, i in enumerate(who):
            bars = np.flatnonzero(self.traded[: t + 1, i])[-BARS:]
            c, m, volume = self.close[bars, i], self.spy[bars], self.volume[bars, i]
            r, mr = c[1:] / c[:-1] - 1, m[1:] / m[:-1] - 1
            beta = ((r - r.mean()) * (mr - mr.mean())).mean() / mr.var()
            own = (r - beta * mr)[:-21]
            quarter = volume[-63:]
            busiest = len(r) - 63 + int(np.argmax(quarter))
            day = np.log(c / self.open[bars, i])[1:]
            out[row] = (
                c[-22] / c[0] - 1,
                own.sum() / (own.std() * np.sqrt(len(own)) + 1e-9),
                c[-1] / self.high[bars[1:], i].max(),
                1 - c[-1] / c[-6],
                1 - c[-1] / c[-22],
                -r[-63:].std(),
                -np.sort(r[-21:])[-5:].mean(),
                r[busiest] - mr[busiest],
                np.log((volume[-5:].mean() + 1) / (quarter.mean() + 1)),
                -beta,
                float(self.symbols[i] in strong),
                day[:-21].sum(),
                -day[-21:].sum(),
            )
        return np.nan_to_num(np.column_stack([_rank(x) for x in out.T]))

    def groups(self, t: int, who: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Exposure of each stock to what stocks share: volatility, beta and the main groups that moved together last year."""
        c = pd.DataFrame(self.close[t - BARS + 1 : t + 1][:, who]).ffill().to_numpy()
        with np.errstate(invalid="ignore"):
            r = np.clip(np.nan_to_num(c[1:] / c[:-1] - 1), -0.25, 0.25)
        r = r / (r.std(0) + 1e-9)
        r -= r.mean(1, keepdims=True)
        _, vectors = np.linalg.eigh(r @ r.T)
        v = r.T @ vectors[:, -GROUPS:]
        v /= np.linalg.norm(v, axis=0) + 1e-12
        return np.column_stack([np.ones(len(who)), x[:, SIGNALS.index("calm")], x[:, SIGNALS.index("lowbeta")], v])

    def week(self, session, strong: set[str]):
        """(stocks, clean signals, group exposures) of one weekly decision, or None without enough data."""
        t = self.row(session)
        if t < BARS - 1:
            return None
        who = self.universe(t)
        if len(who) < MIN_STOCKS:
            return None
        x = self.signals(t, who, strong)
        base = self.groups(t, who, x)
        return who, _clean(x, base), base

    def outcome(self, session, who: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Rank of each stock's own return from the next open until 20 sessions after the decision; NaN if it could not be bought."""
        t = self.row(session)
        r = np.where(self.traded[t + 1, who], self.last[t + HORIZON, who] / self.open[t + 1, who] - 1, np.nan)
        ok, y = np.isfinite(r), np.full(len(who), np.nan)
        y[ok] = _rank(_clean(_rank(r[ok]), base[ok]))
        return y

    def state(self, session) -> np.ndarray | None:
        """How the market looks: SPY against its 200-day average, its volatility, and the spread between stocks in the last 4 weeks."""
        t = self.row(session)
        before = self.row(decision_session(pd.Timestamp(session).date() - timedelta(weeks=4)))
        if t < BARS - 1 or before < 0:
            return None
        who = self.universe(t)
        if len(who) < MIN_STOCKS:
            return None
        s = self.spy[: t + 1]
        month = np.nan_to_num(self.last[t, who] / self.last[before, who] - 1)
        return np.array([s[-1] / s[-200:].mean() - 1, np.diff(np.log(s[-64:])).std(ddof=1), month.std()])


class Memory:
    """The past weeks: date, number of stocks, market state and the sums that the regression needs."""

    def __init__(self, table: pd.DataFrame):
        self.table = table

    @classmethod
    def load(cls, base: Path, added: Path) -> Memory:
        with np.load(base) as z:
            t = pd.DataFrame(z["values"].astype(float), columns=COLUMNS[1:])
            t.insert(0, "session", z["session"])
        if added.exists():
            t = pd.concat([t, pd.read_csv(added)], ignore_index=True)
        return cls(t)

    def last_week(self) -> pd.Timestamp:
        return pd.Timestamp(str(int(self.table["session"].iloc[-1])))

    @staticmethod
    def row(session, state: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict:
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        values = [int(pd.Timestamp(session).strftime("%Y%m%d")), len(y), *state, *(x.T @ x)[_UPPER], *(x.T @ y)]
        return dict(zip(COLUMNS, values))

    def weights(self, today: np.ndarray, waiting: list[np.ndarray]) -> tuple[np.ndarray, pd.Series]:
        """(weight of every signal, dates learned from). `waiting` = states of the weeks whose outcome is still open."""
        past = self.table[list(STATE)].to_numpy()
        seen = np.vstack([past, *[w[None] for w in waiting], today[None]])
        place = np.full(seen.shape, np.nan)                 # each week as a percentile of what was known by then
        for k in range(seen.shape[1]):
            x = seen[:, k]
            for w in np.flatnonzero(np.isfinite(x)):
                known = x[: w + 1][np.isfinite(x[: w + 1])]
                if len(known) >= 52:
                    place[w, k] = ((known < x[w]).sum() + ((known == x[w]).sum() + 1) / 2) / len(known)
        ok = np.flatnonzero(np.isfinite(place[: len(past)]).all(1) & (self.table["n"].to_numpy() > MIN_STOCKS))
        distance = ((place[ok] - place[-1]) ** 2).sum(1)
        near = ok[np.argsort(distance, kind="stable")[: max(MIN_NEAREST, int(NEAREST * len(ok)))]]
        total = self.table.iloc[near].sum()
        xx = np.zeros((len(SIGNALS), len(SIGNALS)))
        xx[_UPPER] = total[[c for c in COLUMNS if c.startswith("xx")]]
        xx = xx + np.triu(xx, 1).T
        xy = total[[c for c in COLUMNS if c.startswith("xy")]].to_numpy()
        w = np.linalg.solve(xx / total["n"] + RIDGE * np.eye(len(xy)), xy / total["n"])
        return w, self.table["session"].iloc[np.sort(near)].astype(int)


def score(panel: Panel, spy: pd.DataFrame, session, lists, memory: Memory, min_price: float):
    """(score of every stock, new memory rows, what was learned) for the decision at the close of `session`.

    `lists(day)` returns the Strong Buy names published before `day` (an empty set when there is no fresh list).
    """
    market, today = Market(panel, spy, min_price), pd.Timestamp(session)
    now, state = market.week(today, lists(today)), market.state(today)
    if now is None or state is None:
        return pd.Series(dtype=float), [], None

    new, waiting, day = [], [], memory.last_week() + timedelta(days=7)
    while (d := pd.Timestamp(decision_session(day.date()))) < today:
        past = market.state(d)
        if past is not None:
            if market.row(d) + HORIZON <= market.row(today):
                who, x, base = market.week(d, lists(d))
                new.append(Memory.row(d, past, x, market.outcome(d, who, base)))
            else:
                waiting.append(past)
        day += timedelta(days=7)
    if new:
        memory = Memory(pd.concat([memory.table, pd.DataFrame(new)], ignore_index=True))

    weights, learned_from = memory.weights(state, waiting)
    who, x, _ = now
    years = (learned_from // 10000).value_counts()
    info = {"weights": dict(zip(SIGNALS, weights.round(4).tolist())), "weeks": len(learned_from),
            "years": {int(y): int(n) for y, n in years.head(4).items()}, "state": dict(zip(STATE, state.round(4).tolist()))}
    return pd.Series(x @ weights, index=market.symbols[who]), new, info
