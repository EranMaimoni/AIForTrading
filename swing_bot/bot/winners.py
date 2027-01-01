"""Fifteen bots that buy last year's best stocks of the S&P 500 once a year (protocols 30, 31, 35, 39 and 41).

The list needs the members of the index on the last day of the year. No source that is open to this code has them, so the list of
every year is written here by hand, from published rankings checked against the prices, before the first open of the new year.
"""
from __future__ import annotations

from datetime import date

# year: the best of the index, first to last, with the gain of the year in percent. A stock that joined during the year counts.
LISTS = {2026: {"MRNA": 765, "OKTA": 188, "DELL": 187, "SNDK": 182, "PANW": 179}}
# bot: (how many stocks, only when the index is above its 200-day average)
BOTS = {"top5": (5, False), "top5_200": (5, True), "top3": (3, False), "top1_200": (1, True), "top3_200": (3, True), "top1": (1, False), "top3_own": (3, False),
        "top1_own": (1, False), "top3_half": (3, False), "top3_gold": (5, False), "top3_target": (3, False), "top3_bear": (3, False), "top3_four": (12, False),
        "top3_four_200": (12, True), "top3_calm": (12, True)}
# the bots that look again once a month: a stock below its own 200-day average is sold, and bought back once it is above (protocol 35)
MONTHLY = ("top3_own",)
# the same rule, and every stock or fund has its own share of the money (protocol 39)
PLANS = ("top1_own", "top3_half", "top3_gold", "top3_target", "top3_bear", "top3_four", "top3_four_200", "top3_calm")
# four lists a year, each with a quarter of the money. In the last two a list that starts while the index is below its average stays in the index for its whole year (protocol 41)
FOUR = ("top3_four", "top3_four_200", "top3_calm")
# only for FOUR: the best three over the twelve months that ended with a quarter, written by hand like LISTS. The end of December is in LISTS.
QUARTERS: dict[str, dict[str, int]] = {}
FIRST, TARGET, STEP = "2026-12", 0.40, 0.03


def wanted(name: str, entry: date, above: bool) -> list[str] | None:
    """The stocks to hold from the open of `entry` until the end of its year; None while the list is not written yet."""
    n, careful = BOTS[name]
    if entry.year - 1 not in LISTS:
        return None
    return [] if careful and not above else list(LISTS[entry.year - 1])[:n]


def quarters(entry: date) -> list[str]:
    """The last four ends of quarters before `entry`, from the first list on."""
    out, y, m = [], entry.year, (entry.month - 1) // 3 * 3
    for _ in range(4):
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y}-{m:02d}")
        m -= 3
    return [q for q in reversed(out) if q >= FIRST]


def three(quarter: str) -> list[str] | None:
    got = LISTS.get(int(quarter[:4])) if quarter.endswith("-12") else QUARTERS.get(quarter)
    return None if got is None else list(got)[:3]


def key(name: str, entry: date) -> str | None:
    """Changes when there is something to decide: a new month, or a list that was written late."""
    if name in FOUR:
        lists = [q for q in quarters(entry) if three(q)]
        return f"{entry:%Y-%m}:" + ",".join(lists) if lists else None
    return f"{entry:%Y-%m}" if entry.year - 1 in LISTS else None


def listed(name: str, entry: date, markets: dict[str, bool]) -> list[tuple[str, float]]:
    """The stocks of the lists that count now, each with its full share. With four dates a stock can be there twice. `markets`: was the index above its average when the quarter ended."""
    if name in FOUR:
        return [(q, 1 / 12) for quarter in quarters(entry) if not BOTS[name][1] or markets.get(quarter, False) for q in three(quarter) or ()]
    n = 1 if name == "top1_own" else 3
    return [(q, (0.5 if name in ("top3_half", "top3_gold") else 1) / n) for q in list(LISTS[entry.year - 1])[:n]]


def plan(name: str, entry: date, x, markets: dict[str, bool]) -> tuple[dict[str, float], set[str]]:
    """{symbol: share of the book} from the open of `entry`, and the symbols of the lists without a price tonight. The rest of the money is in the index."""
    picks = listed(name, entry, markets)
    if name == "top3_bear" and not x["above200"]["SPY"]:
        return {"IEF": 1.0}, set()
    out, unknown = {}, {q for q, _ in picks if q not in x.index or not x["atr"][q] > 0}
    for q, w in picks:
        if q not in unknown and x["above200"][q]:
            if name in ("top3_target", "top3_calm"):
                w *= min(1.0, TARGET / max(0.05, -float(x["calm"][q]) * 252 ** 0.5))
            out[q] = out.get(q, 0) + w
    return out | ({"IEF": 0.25, "GLD": 0.25} if name == "top3_gold" else {}), unknown


def warning(memo: dict, entry: date) -> str:
    return f"חסרה רשימת המניות הטובות של {entry.year - 1} ב-bot/winners.py, ובוטי המנצחות מחכים לה" if entry.year - 1 not in LISTS and memo.get("winners") != str(entry.year) else "".join(
        f"חסרות שלוש המניות הטובות של 12 החודשים עד {q} ב-QUARTERS שב-bot/winners.py, ורבע מכל בוט עם 4 תאריכים מחכה להן" for q in quarters(entry)[-1:] if three(q) is None)
