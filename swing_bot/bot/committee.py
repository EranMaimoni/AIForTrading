"""The committee behind the analyst book: seven independent analysts, each with one job, and a vote.

    python -m bot.committee brief SYMBOL --out DIR        one sheet per role, with only the numbers that role needs
    python -m bot.committee chart SYMBOL --out DIR        the technician's sheet: a blind chart
    python -m bot.committee count SYMBOL --votes DIR [--record --theme SECTOR]

Every analyst runs alone: it does not see the others, the earlier analysis of the company, or the result of the vote.
Each one writes ROLE.json (the form is in COMMITTEE.md). `count` checks the forms, counts the votes and, with --record,
writes the votes and passes the decision to the rules of the analyst book. DIR must be outside the repository: the
sheets hold forecasts that are for personal use only.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import analyst
from .prices import fetch
from .themes import read, value
from .weights import middle, scored, weights
from .run import append_csv, last_complete_session, next_open

ROLES = analyst.ROLE_NAMES
SEES = {"accountant": ("business", "cash", "red"), "valuer": ("business", "cash", "price"), "industry": ("business",), "skeptic": ("business", "cash", "price", "chart", "red"), "expectations": ("price", "chart"), "social": ("chart",)}
VOTES, MONTHS = ("buy", "watch", "reject"), 36
CASES = ("bear", "base", "bull")


def problems(v: dict, role: str) -> list[str]:
    """Why a form cannot be counted."""
    bad = [] if v.get("role") == role else ["wrong role"]
    bad += [] if v.get("vote") in VOTES else ["vote must be buy, watch or reject"]
    p = v.get("beats_spy")
    bad += [] if isinstance(p, (int, float)) and 0 < p < 1 else ["beats_spy must be a probability"]
    try:
        m, q = zip(*[(float(v[k][0]), float(v[k][1])) for k in CASES])
        if not (0 <= m[0] < m[1] < m[2] and min(q) > 0 and abs(sum(q) - 1) < 0.011):
            bad.append("scenarios must rise and their probabilities add up to 1")
    except (KeyError, TypeError, ValueError, IndexError):
        bad.append("three scenarios are needed")
    bad += [f"missing: {k}" for k in ("reason", "against", "breaks") if not str(v.get(k, "")).strip()]
    if role != "technical":                                # the technician works from the price alone
        bad += [] if len({u for u in v.get("sources", []) if str(u).startswith("http")}) >= 2 else ["two sources are needed"]
    return bad


def blind(bars: pd.DataFrame, spy: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """The chart without a name, a price or a date: today = 100, rows counted back in trading days, volume against its median year."""
    f = bars["factor"] / (bars["close"] * bars["factor"]).iloc[-1] * 100
    t = pd.DataFrame({k: bars[k] * f for k in ("open", "high", "low", "close")})
    t["volume"] = bars["dollar_volume"] / bars["dollar_volume"].rolling(252, min_periods=60).median()
    m = (spy["close"] * spy["factor"]).reindex(t.index).ffill()
    t["index"] = m / m.iloc[-1] * 100
    c, week = t["close"], t["close"].groupby(t.index.to_period("W")).last()

    def rsi(x: pd.Series) -> float:
        d = x.diff()
        up, down = (v.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1] for v in (d.clip(lower=0), -d.clip(upper=0)))
        return 100 * up / (up + down) if up + down else 50.0

    away = lambda x, n: f"{x.iloc[-1] / x.tail(n).mean() - 1:+.0%}" if len(x) >= n else "?"
    last = t.tail(60)
    rise = last["close"].diff() > 0
    L = ["Unnamed stock. Today's close = 100. Row -1 is today, -2 the day before. volume 1.0 = a normal day; index = the broad market.",
         f"distance from the average: 50 days {away(c, 50)} | 200 days {away(c, 200)} | 200 weeks {away(week, 200)}",
         f"200-day average, change in a month: {c.rolling(200).mean().pct_change(21).iloc[-1]:+.1%}" if len(c) > 221 else "200-day average: too short",
         f"RSI 14: daily {rsi(c):.0f} | weekly {rsi(week):.0f}",
         f"from the 252-day high {100 / t['high'].tail(252).max() - 1:+.0%} | above the 252-day low {100 / t['low'].tail(252).min() - 1:+.0%}",
         "against the index: " + " | ".join(f"{n} days {(c.iloc[-1] / c.iloc[-n - 1]) / (t['index'].iloc[-1] / t['index'].iloc[-n - 1]) - 1:+.0%}" for n in (21, 63, 126, 252) if len(c) > n),
         f"volume in the last 60 days: rising days {last['volume'][rise].mean():.2f}, falling days {last['volume'][~rise].mean():.2f}"]
    t.index = range(-len(t), 0)
    t.index.name = "row"
    return "\n".join(L) + "\n", t.round(2)


def pooled(votes: list[dict], w: dict | None = None) -> dict[str, tuple[float, float]]:
    """One set of scenarios: the weighted median multiple and the weighted average probability."""
    w = w or {}
    k = [w.get(v["role"], 1.0) for v in votes]
    p = {c: sum(x * float(v[c][1]) for x, v in zip(k, votes)) for c in CASES}
    total = sum(p.values())
    return {c: (round(middle([float(v[c][0]) for v in votes], k), 2), p[c] / total) for c in CASES}


def decide(votes: list[dict], w: dict | None = None) -> tuple[str, str]:
    """More than half of the weight buys or rejects, everything else is watched. The accountant can stop a purchase: numbers that cannot be trusted make every other opinion worthless."""
    w = w or {}
    share = {k: sum(w.get(v["role"], 1.0) for v in votes if v["vote"] == k) / sum(w.get(v["role"], 1.0) for v in votes) for k in VOTES}
    if any(v["role"] == "accountant" and v.get("veto") for v in votes):
        return ("reject", "majority") if share["reject"] > 0.5 else ("watch", "veto of the accountant")
    for k in ("buy", "reject"):
        if share[k] > 0.5:
            return k, "majority"
    return "watch", "no majority"


def load(folder: Path) -> list[dict]:
    out, bad = [], []
    for role in ROLES:
        f = folder / f"{role}.json"
        try:
            v = json.loads(f.read_text())
            wrong = problems(v, role)
        except (OSError, ValueError) as e:
            wrong, v = [repr(e)[:80]], None
        bad += [f"{role}: {w}" for w in wrong]
        out.append(v)
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    return out


def outside(out: Path) -> Path:
    repo = Path(__file__).resolve().parents[2]
    if repo in out.resolve().parents or out.resolve() == repo:
        raise SystemExit("REFUSED: the sheets must stay outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    return out


def prices(symbol: str, now: datetime) -> pd.DataFrame | None:
    return fetch(symbol, str(now.date() - timedelta(days=1500)), str(last_complete_session(now)))


def chart(symbol: str, now: datetime, out: Path) -> None:
    """The technician's sheet. It needs prices only, so it does not wait for the statements."""
    out, bars, spy = outside(out), prices(symbol, now), prices("SPY", now)
    if bars is None or len(bars) < 253:
        raise SystemExit("REFUSED: less than a year of prices")
    text, table = blind(bars, spy)
    (out / "technical.txt").write_text(text)
    table.to_csv(out / "technical.csv")
    print("chart in", out)


def brief(symbol: str, now: datetime, out: Path) -> None:
    out = outside(out)
    m, text = analyst.dossier(symbol, now, prices("SPY", now))
    if not m:
        raise SystemExit("REFUSED: " + text)
    head, *lines = text.split("\n")
    for role, keys in SEES.items():
        (out / f"{role}.txt").write_text("\n".join([head] + [x for x in lines if x.startswith(keys)]) + "\n")
    print("sheets in", out)


def main(argv=None, state: Path = analyst.STATE, now: datetime | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("brief", "chart", "count"))
    p.add_argument("symbol")
    p.add_argument("--out", type=Path)
    p.add_argument("--votes", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--theme", default="")
    a, now = p.parse_args(argv), now or datetime.now(timezone.utc)
    symbol = a.symbol.upper()
    if a.command in ("brief", "chart"):
        (brief if a.command == "brief" else chart)(symbol, now, a.out)
        return 0
    votes = load(a.votes)
    _, marks, spy, _ = value(state, now, analyst.SLOTS, analyst.NO_STOP)
    w = weights(scored(read(state / "votes.csv"), marks, spy), ROLES)
    action, how = decide(votes, w)
    cases = pooled(votes, w)
    r = {k: f"{m:g}:{q:.4f}" for k, (m, q) in cases.items()} | {"months": MONTHS}
    year, balance = analyst.outlook(r)
    for v in votes:
        one, _ = analyst.outlook({k: f"{v[k][0]}:{v[k][1]}" for k in CASES} | {"months": MONTHS})
        print(f"{v['role']:13} weight {w[v['role']]:.2f}  {v['vote']:7} beats SPY {v['beats_spy']:.0%}  expected {one:+.0%} a year{'  VETO' if v.get('veto') else ''}")
    chance = [v["beats_spy"] for v in votes]
    if decide(votes)[0] != action:
        print("with equal weights the vote would be:", decide(votes)[0])
    print(f"decision: {action} ({how}) | together {year:+.1%} a year, gain against loss {balance:.1f} | chance to beat SPY {sum(w[v['role']] * v['beats_spy'] for v in votes) / sum(w[v['role']] for v in votes):.0%}, from {min(chance):.0%} to {max(chance):.0%}")
    if not a.record:
        return 0
    join = lambda k: " ".join(f"{ROLES[v['role']]}: {str(v[k]).strip()}" for v in votes)
    call = lambda act: analyst.main([act, symbol, "--theme", a.theme, "--months", str(MONTHS), "--change", f"ועדה: {how}. " + join("against"), "--why", join("reason"), "--breaks", join("breaks"), "--flags", str(votes[0].get("flags", "")),
                                     *[x for k in CASES for x in (f"--{k}", str(cases[k][0]), str(cases[k][1]))], *[x for u in dict.fromkeys(u for v in votes for u in v["sources"]) for x in ("--source", u)]], state, now)
    failed = call(action)
    if failed and action == "buy":                       # a majority wants it, but the scenarios do not justify the price
        action, failed = "watch", call("watch")
    if failed:
        return 1
    append_csv(state / "votes.csv", [{"decided_at": now.isoformat(timespec="seconds"), "session": str(next_open(now)), "symbol": symbol, "role": v["role"], "vote": v["vote"], "beats_spy": v["beats_spy"], **{k: f"{v[k][0]}:{v[k][1]}" for k in CASES}, "veto": bool(v.get("veto")), "decision": action, "weight": w[v["role"]]} for v in votes])
    return analyst.main(["report"], state, now)


if __name__ == "__main__":
    sys.exit(main())
