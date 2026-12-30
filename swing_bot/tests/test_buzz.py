from datetime import datetime, timezone

import pytest
import requests

from bot import buzz as b

NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)


def test_mentions():
    rows = [{"ticker": "AAA", "mentions": 300, "mentions_24h_ago": 200, "rank": 2, "rank_24h_ago": 5}, {"ticker": "NEW", "mentions": 4, "mentions_24h_ago": None, "rank": 9}]
    assert "300 (+50%" in b.mentions(rows, "AAA") and "4 (?" in b.mentions(rows, "NEW") and "not among" in b.mentions(rows, "ZZZ")


def test_tags_count_the_mood_and_drop_the_user():
    m = [{"body": f"up\n{i}", "created_at": f"2026-12-30T0{i}:00:00Z", "user": {"username": "secret_name"}, "entities": {"sentiment": s}} for i, s in enumerate(({"basic": "Bullish"}, {"basic": "Bearish"}, None))]
    text = "\n".join(b.tags(m))
    assert "bullish 1, bearish 1, no tag 1 | 2 messages an hour" in text and "secret_name" not in text and "up 0" in text


def test_a_site_that_refuses_is_reported_and_the_rest_continue(monkeypatch):
    def refuse(*a):
        r = requests.Response(); r.status_code = 403
        raise requests.HTTPError(response=r)
    monkeypatch.setattr(b, "SOURCES", {"Reddit": refuse, "Other": lambda *a: ["fine"]})
    t = b.sheet("AAA", "Alpha", NOW)
    assert "Reddit: not available (403)" in t and "fine" in t


def test_the_sheet_stays_outside_the_repository():
    from bot.analyst import STATE
    with pytest.raises(SystemExit, match="outside"):
        from bot.committee import outside
        outside(STATE / "x")
