"""Seven bots that buy last year's best stocks of the S&P 500 once a year (protocols 30, 31 and 35).

The list needs the members of the index on the last day of the year. No source that is open to this code has them, so the list of
every year is written here by hand, from published rankings checked against the prices, before the first open of the new year.
"""
from __future__ import annotations

from datetime import date

# year: the best of the index, first to last, with the gain of the year in percent. A stock that joined during the year counts.
LISTS = {2026: {"MRNA": 765, "OKTA": 188, "DELL": 187, "SNDK": 182, "PANW": 179}}
# bot: (how many stocks, only when the index is above its 200-day average)
BOTS = {"top5": (5, False), "top5_200": (5, True), "top3": (3, False), "top1_200": (1, True), "top3_200": (3, True), "top1": (1, False), "top3_own": (3, False)}
# the bots that look again once a month: a stock below its own 200-day average is sold, and bought back once it is above (protocol 35)
MONTHLY = ("top3_own",)


def wanted(name: str, entry: date, above: bool) -> list[str] | None:
    """The stocks to hold from the open of `entry` until the end of its year; None while the list is not written yet."""
    n, careful = BOTS[name]
    if entry.year - 1 not in LISTS:
        return None
    return [] if careful and not above else list(LISTS[entry.year - 1])[:n]


def warning(memo: dict, entry: date) -> str:
    return f"חסרה רשימת המניות הטובות של {entry.year - 1} ב-bot/winners.py, ושבעת בוטי המנצחות מחכים לה" if entry.year - 1 not in LISTS and memo.get("winners") != str(entry.year) else ""
