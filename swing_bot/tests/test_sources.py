from datetime import date

from bot import sources as s


class Answer:
    def __init__(self, data): self.data = data
    def json(self): return self.data


def test_rising_counts_every_year_even_an_empty_one(monkeypatch):
    y = date.today().year
    monkeypatch.setattr(s, "get", lambda *a, **k: Answer({"group_by": [{"key": str(y), "count": 7}]}))
    assert s.rising("x").endswith(f"{y - 1}: 0, {y}: 7")


def test_a_closed_source_is_reported_and_does_not_hide_the_others(monkeypatch, capsys):
    def closed(q): raise ConnectionError("closed")
    closed.__name__ = "arxiv"
    monkeypatch.setattr(s, "arxiv", closed); monkeypatch.setattr(s, "openalex", lambda q: ["paper"]); monkeypatch.setattr(s, "pubmed", lambda q: [])
    monkeypatch.setattr(s.openalex, "__name__", "openalex"); monkeypatch.setattr(s.pubmed, "__name__", "pubmed")
    s.main(["papers", "x"]); out = capsys.readouterr().out
    assert "arxiv: x: NOT READ" in out and "paper" in out
