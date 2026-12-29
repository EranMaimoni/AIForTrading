"""Weekly Zacks Rank snapshots from the public DoltHub database post-no-preference/earnings.

The ranking is licensed for personal use only, so the lists are never written to this repository;
only the names that the paper account actually buys appear in the ledger.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/earnings/master"
WINDOW = 14           # days per request: two or three snapshots, safely under the API's 1000-row cap
MIN_ROWS = 50         # fewer rows than this is a partial upload, not a snapshot


def _query(sql: str, tries: int = 8) -> list[dict]:
    error = ""
    for attempt in range(tries):
        try:
            d = requests.get(API, params={"q": sql}, timeout=70).json()
            if d.get("query_execution_status") == "Success":
                return d["rows"]
            error = f"{d.get('query_execution_status')}: {d.get('query_execution_message', '')[:200]}"
        except (requests.RequestException, ValueError) as e:
            error = repr(e)[:200]
        time.sleep(5 * (attempt + 1))
    raise ConnectionError(f"DoltHub: {error}")


def snapshots(before, days: int) -> dict[pd.Timestamp, set[str]]:
    """Strong Buy lists dated in the `days` days before `before` (that day itself excluded)."""
    end = pd.Timestamp(before) - pd.Timedelta(days=1)
    start = pd.Timestamp(before) - pd.Timedelta(days=days)
    out: dict[pd.Timestamp, set[str]] = {}
    while end >= start:
        lo = max(start, end - pd.Timedelta(days=WINDOW - 1))
        rows = _query(f"select date, act_symbol from rank_score where date>='{lo.date()}' and date<='{end.date()}' and `rank`='Strong Buy'")
        for r in rows:
            out.setdefault(pd.Timestamp(r["date"]), set()).add(r["act_symbol"])
        end = lo - pd.Timedelta(days=1)
    return {d: s for d, s in sorted(out.items()) if len(s) >= MIN_ROWS}


def newest(lists: dict[pd.Timestamp, set[str]], before, max_age_days: int = 9):
    """(date, symbols) of the newest list dated before `before`; (None, empty) if it is too old or missing."""
    day = pd.Timestamp(before)
    ok = [d for d in lists if d < day and (day - d).days <= max_age_days]
    return (max(ok), lists[max(ok)]) if ok else (None, set())


def streaks(lists: dict[pd.Timestamp, set[str]], decision_day, weeks: int) -> tuple[pd.Timestamp | None, dict[str, int]]:
    """How many weekly decisions in a row (this one included, at most `weeks`) each current name has been on the list."""
    day = pd.Timestamp(decision_day)
    snap, alive = newest(lists, day)
    count = {s: 1 for s in alive}
    for w in range(1, weeks):
        _, names = newest(lists, day - pd.Timedelta(weeks=w))
        alive = alive & names
        for s in alive:
            count[s] += 1
    return snap, count
