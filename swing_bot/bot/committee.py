"""The committee behind the analyst book: five independent analysts, each with one job, and a vote.

    python -m bot.committee brief SYMBOL --out DIR        one sheet per role, with only the numbers that role needs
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
from statistics import mean, median

from . import analyst
from .prices import fetch
from .run import append_csv, last_complete_session, next_open

ROLES = {"accountant": "רואה החשבון", "valuer": "מעריך השווי", "industry": "מומחה הענף", "skeptic": "הספקן", "expectations": "אנליסט הציפיות"}
SEES = {"accountant": ("business", "cash", "red"), "valuer": ("business", "cash", "price"), "industry": ("business",), "skeptic": ("business", "cash", "price", "chart", "red"), "expectations": ("price", "chart")}
VOTES, NEEDED, MONTHS = ("buy", "watch", "reject"), 3, 36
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
    bad += [] if len({u for u in v.get("sources", []) if str(u).startswith("http")}) >= 2 else ["two sources are needed"]
    return bad


def pooled(votes: list[dict]) -> dict[str, tuple[float, float]]:
    """One set of scenarios: the median multiple and the average probability of the analysts."""
    p = {k: mean(float(v[k][1]) for v in votes) for k in CASES}
    total = sum(p.values())
    return {k: (round(median(float(v[k][0]) for v in votes), 2), p[k] / total) for k in CASES}


def decide(votes: list[dict]) -> tuple[str, str]:
    """A majority buys or rejects, everything else is watched. The accountant can stop a purchase: numbers that cannot be trusted make every other opinion worthless."""
    n = {k: sum(v["vote"] == k for v in votes) for k in VOTES}
    if any(v["role"] == "accountant" and v.get("veto") for v in votes):
        return ("reject", "majority") if n["reject"] >= NEEDED else ("watch", "veto of the accountant")
    for k in ("buy", "reject"):
        if n[k] >= NEEDED:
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


def brief(symbol: str, now: datetime, out: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    if repo in out.resolve().parents or out.resolve() == repo:
        raise SystemExit("REFUSED: the sheets must stay outside the repository")
    spy = fetch("SPY", str(now.date() - timedelta(days=400)), str(last_complete_session(now)))
    m, text = analyst.dossier(symbol, now, spy)
    if not m:
        raise SystemExit("REFUSED: " + text)
    head, *lines = text.split("\n")
    out.mkdir(parents=True, exist_ok=True)
    for role, keys in SEES.items():
        (out / f"{role}.txt").write_text("\n".join([head] + [x for x in lines if x.startswith(keys)]) + "\n")
    print("sheets in", out)


def main(argv=None, state: Path = analyst.STATE, now: datetime | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("brief", "count"))
    p.add_argument("symbol")
    p.add_argument("--out", type=Path)
    p.add_argument("--votes", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--theme", default="")
    a, now = p.parse_args(argv), now or datetime.now(timezone.utc)
    symbol = a.symbol.upper()
    if a.command == "brief":
        brief(symbol, now, a.out)
        return 0
    votes = load(a.votes)
    action, how = decide(votes)
    cases = pooled(votes)
    r = {k: f"{m:g}:{q:.4f}" for k, (m, q) in cases.items()} | {"months": MONTHS}
    year, balance = analyst.outlook(r)
    for v in votes:
        one, _ = analyst.outlook({k: f"{v[k][0]}:{v[k][1]}" for k in CASES} | {"months": MONTHS})
        print(f"{v['role']:13} {v['vote']:7} beats SPY {v['beats_spy']:.0%}  expected {one:+.0%} a year{'  VETO' if v.get('veto') else ''}")
    chance = [v["beats_spy"] for v in votes]
    print(f"decision: {action} ({how}) | together {year:+.1%} a year, gain against loss {balance:.1f} | chance to beat SPY {mean(chance):.0%}, from {min(chance):.0%} to {max(chance):.0%}")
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
    append_csv(state / "votes.csv", [{"decided_at": now.isoformat(timespec="seconds"), "session": str(next_open(now)), "symbol": symbol, "role": v["role"], "vote": v["vote"], "beats_spy": v["beats_spy"], **{k: f"{v[k][0]}:{v[k][1]}" for k in CASES}, "veto": bool(v.get("veto")), "decision": action} for v in votes])
    return 0


if __name__ == "__main__":
    sys.exit(main())
