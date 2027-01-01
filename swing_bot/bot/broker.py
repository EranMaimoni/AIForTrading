"""Paper broker: one `Book` is one imaginary account. No order ever leaves this program.

Fill rules (identical to the backtest engine in research/engine2.py):
* an order is decided on data up to a close and fills at the open of a later session;
* stop and target orders rest in the market every day, including the entry day;
* if one day touches both, the stop is assumed to have come first;
* a gap through the stop or the target fills at the open, not at the order price;
* time exits fill at the open after the decision;
* a stock that stops trading for 10 sessions is closed at its last price.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

MISSING_LIMIT = 10


@dataclass
class Order:
    symbol: str
    session: str          # the open at which it fills
    atr: float            # in quoted dollars at the decision close
    cost: float           # spread + slippage per side, fraction of price
    ref_price: float      # decision close, for the order sheet
    decided_at: str = ""
    weight: float = 0.0   # share of the book; 0 = one slot


@dataclass
class Position:
    symbol: str
    shares: float
    entry_session: str
    entry_price: float
    stop: float           # 0 = no stop
    target: float         # 0 = no target
    high_close: float
    last_close: float
    cost: float
    sessions_held: int = 0
    dividends: float = 0.0
    exit_reason: str = ""  # set at a decision, executed at the next open
    missing: int = 0


@dataclass
class Rules:
    slots: int
    stop_atr: float
    target_atr: float
    trail_atr: float
    max_sessions: int     # 0 = no limit
    commission: float


@dataclass
class Book:
    name: str
    cash: float
    rules: Rules
    positions: list[Position] = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)
    equity: float = 0.0

    def __post_init__(self):
        self.equity = self.equity or self.cash

    # ------------------------------------------------------------------ one trading day
    def process(self, session: str, bar_of) -> list[dict]:
        """Run one session. `bar_of(symbol)` returns the quoted bar or None. Returns closed trades."""
        closed: list[dict] = []
        for p in list(self.positions):
            bar = bar_of(p.symbol)
            if bar is None:
                p.missing += 1
                if p.missing >= MISSING_LIMIT:
                    self._close(p, session, p.last_close, "delisted", closed)
                continue
            p.missing = 0
            self._corporate_actions(p, bar)
            if p.exit_reason:
                self._close(p, session, bar["open"], p.exit_reason, closed)
            elif bar["open"] <= p.stop:
                self._close(p, session, bar["open"], "stop", closed)
            elif p.target and bar["open"] >= p.target:
                self._close(p, session, bar["open"], "target", closed)

        for o in [o for o in self.orders if o.session <= session]:   # "<" only if the exchange closed unexpectedly
            bar = bar_of(o.symbol)
            if bar is not None:
                self._open(o, session, bar["open"])
        self.orders = [o for o in self.orders if o.session > session]
        self._opened()

        value = 0.0
        for p in list(self.positions):
            bar = bar_of(p.symbol)
            if bar is not None:
                if bar["low"] <= p.stop:
                    self._close(p, session, p.stop, "stop", closed)
                    continue
                if p.target and bar["high"] >= p.target:
                    self._close(p, session, p.target, "target", closed)
                    continue
                p.last_close = bar["close"]
                p.high_close = max(p.high_close, bar["close"])
            p.sessions_held += 1
            value += p.shares * p.last_close
        self.equity = self.cash + value
        return closed

    # ------------------------------------------------------------------ the weekly decision
    def maintain(self, atr_of, keep: set[str] | None = None) -> None:
        """At a decision close: schedule exits and ratchet trailing stops (never down).

        With `keep`, a stock that is no longer in it is sold."""
        for p in self.positions:
            if p.missing:                       # halted today: reviewed at the next decision
                continue
            if self.rules.max_sessions and p.sessions_held >= self.rules.max_sessions:
                p.exit_reason = "time"
            elif keep is not None and p.symbol not in keep:
                p.exit_reason = "rank"
            elif self.rules.trail_atr:
                atr = atr_of(p.symbol)
                if atr:
                    p.stop = max(p.stop, p.high_close - self.rules.trail_atr * atr)

    def free_slots(self) -> int:
        return self.rules.slots - sum(not p.exit_reason for p in self.positions) - len(self.orders)

    def held(self) -> set[str]:
        return {p.symbol for p in self.positions} | {o.symbol for o in self.orders}

    # ------------------------------------------------------------------ internals
    def _opened(self) -> None:
        """Called once a day after the trades of the open; `trader.Sleeve` invests the idle cash here."""

    def _corporate_actions(self, p: Position, bar: dict) -> None:
        if bar["split"] != 1:
            p.shares *= bar["split"]
            for f in ("entry_price", "stop", "target", "high_close", "last_close"):
                setattr(p, f, getattr(p, f) / bar["split"])
        if bar["dividend"]:
            self.cash += p.shares * bar["dividend"]
            p.dividends += p.shares * bar["dividend"]
            keep = max(0.0, 1 - bar["dividend"] / p.last_close)   # orders move with the ex-dividend price
            p.stop, p.target, p.high_close = p.stop * keep, p.target * keep, p.high_close * keep

    def _open(self, o: Order, session: str, price: float) -> None:
        r = self.rules
        if len(self.positions) >= r.slots or any(p.symbol == o.symbol for p in self.positions):
            return
        full = self.equity * o.weight if o.weight else self.equity / r.slots
        value = min(full, max(0.0, self.cash - r.commission) / (1 + o.cost))
        if value < 0.25 * full or not price > 0 or not o.atr > 0:
            return
        self.cash -= value * (1 + o.cost) + r.commission
        self.positions.append(Position(
            symbol=o.symbol, shares=value / price, entry_session=session, entry_price=price,
            stop=price - r.stop_atr * o.atr if r.stop_atr else 0.0,
            target=price + r.target_atr * o.atr if r.target_atr else 0.0,
            high_close=price, last_close=price, cost=o.cost,
        ))

    def _close(self, p: Position, session: str, price: float, reason: str, closed: list[dict]) -> None:
        cost = p.cost * (0.5 if reason == "target" else 1.0)      # a target is a limit order: no spread crossing
        proceeds = p.shares * price * (1 - cost) - self.rules.commission
        paid = p.shares * p.entry_price * (1 + p.cost) + self.rules.commission
        self.cash += proceeds
        self.positions.remove(p)
        closed.append({
            "book": self.name, "symbol": p.symbol, "entry": p.entry_session, "exit": session,
            "entry_price": round(p.entry_price, 4), "exit_price": round(price, 4), "shares": round(p.shares, 4),
            "reason": reason, "sessions": p.sessions_held, "dividends": round(p.dividends, 2),
            "pnl": round(proceeds + p.dividends - paid, 2),
            "return_pct": round(100 * ((proceeds + p.dividends) / paid - 1), 3),
        })

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Book":
        return cls(name=d["name"], cash=d["cash"], rules=Rules(**d["rules"]), equity=d["equity"],
                   positions=[Position(**p) for p in d["positions"]], orders=[Order(**o) for o in d["orders"]])
