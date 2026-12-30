"""How much each member of the committee counts, learned from the results of its own votes.

Every member gives a probability that the stock beats SPY. When a ballot is 3, 6, 12, 24 and 36 months old it is scored:
(probability - what happened)^2, lower is better, compared with the average of the members on the same ballot, so a good or
bad market moves nobody. A ballot counts by its latest age only, and by age / 36: three months say little about three years.
weight = exp(RATE * sum of the scores), scaled to an average of 1 and kept between 0.5 and 2. Everybody starts at 1.
RATE = 2 is the standard rate of the exponential-weights method for squared error; it was not tuned.
"""
from __future__ import annotations

import math

import pandas as pd

VOTES = ("buy", "watch", "reject")
FIXED = {"accountant": 1.5, "valuer": 1.5, "industry": 1.0, "skeptic": 1.0, "expectations": 1.5, "technical": 0.75, "social": 0.5}     # protocol 17, by judgement
AGES, HORIZON, RATE, LOW, HIGH = (3, 6, 12, 24, 36), 36, 2.0, 0.5, 2.0


def decide(votes: list[dict], w: dict | None = None) -> tuple[str, str]:
    """More than half of the weight buys or rejects, everything else is watched. The accountant can stop a purchase: numbers that cannot be trusted make every other opinion worthless."""
    w = w or {}
    share = {k: sum(w.get(v["role"], 1.0) for v in votes if v["vote"] == k) / sum(w.get(v["role"], 1.0) for v in votes) for k in VOTES}
    if any(v["role"] == "accountant" and str(v.get("veto")) == "True" for v in votes):
        return ("reject", "majority") if share["reject"] > 0.5 else ("watch", "veto of the accountant")
    for k in ("buy", "reject"):
        if share[k] > 0.5:
            return k, "majority"
    return "watch", "no majority"


def scored(votes: list[dict], marks: dict, spy: pd.DataFrame) -> list[dict]:
    """One row per member and ballot that is old enough: its edge over the other members and how much the ballot counts."""
    close, opened, today, out = spy["close"] * spy["factor"], spy["open"] * spy["factor"], str(spy.index[-1].date()), []
    ballots: dict[tuple, dict] = {}
    for v in votes:
        ballots.setdefault((v["session"], v["symbol"]), {})[v["role"]] = float(v["beats_spy"])
    for (session, symbol), chance in ballots.items():
        m = marks.get(f"{symbol}@{session}")
        old = [a for a in AGES if str((pd.Timestamp(session) + pd.DateOffset(months=a)).date()) <= today]
        if not m or not old or len(chance) < 2:
            continue
        due = str((pd.Timestamp(session) + pd.DateOffset(months=old[-1])).date())
        won = m[max(d for d in m if d <= due)][1] > close[close.index <= due].iloc[-1] / opened[min(m)]
        loss = {role: (p - won) ** 2 for role, p in chance.items()}
        average = sum(loss.values()) / len(loss)
        out += [{"session": session, "symbol": symbol, "months": old[-1], "role": role, "won": won, "loss": x, "edge": average - x, "counts": old[-1] / HORIZON} for role, x in loss.items()]
    return out


def weights(rows: list[dict], roles) -> dict[str, float]:
    raw = {r: math.exp(RATE * sum(x["edge"] * x["counts"] for x in rows if x["role"] == r)) for r in roles}
    mean = sum(raw.values()) / len(raw)
    return {r: round(min(max(x / mean, LOW), HIGH), 3) for r, x in raw.items()}


def middle(values: list[float], weight: list[float]) -> float:
    """Weighted median; with equal weights it is the ordinary median."""
    pairs, half, total = sorted(zip(values, weight)), sum(weight) / 2, 0.0
    for i, (x, w) in enumerate(pairs):
        total += w
        if math.isclose(total, half):
            return (x + pairs[i + 1][0]) / 2
        if total > half:
            return x
    raise ValueError("no values")


def methods(votes: list[dict], rows: list[dict]) -> list[dict]:
    """Every ballot counted three ways: without weights, with the weights learned by then, and with fixed weights."""
    ballots: dict[tuple, dict] = {}
    for v in votes:
        ballots.setdefault((v["session"], v["symbol"]), {})[v["role"]] = v
    won = {(r["session"], r["symbol"]): r["won"] for r in rows}
    out = []
    for at, members in ballots.items():
        b = list(members.values())
        for name, w in (("equal", {}), ("learned", {v["role"]: float(v.get("weight") or 1) for v in b}), ("fixed", FIXED)):
            k = [w.get(v["role"], 1.0) for v in b]
            chance = sum(x * float(v["beats_spy"]) for x, v in zip(k, b)) / sum(k)
            out.append({"session": at[0], "symbol": at[1], "method": name, "vote": decide(b, w)[0], "chance": chance, "loss": (chance - won[at]) ** 2 if at in won else None})
    return out
