import json

import numpy as np
import pandas as pd
import pytest

from bot import lessons as L
from bot import winners


def test_a_parameter_is_the_bots_with_it_less_the_bots_without_it():
    f = L.features()
    assert len(f) >= 8 and all(len(b) >= L.LEAST_BOTS for b in f.values()) and not set().union(*f.values()) & set(winners.BOTS)
    short, g = f["החזקה קצרה"], np.random.default_rng(0)
    every = {k for b in f.values() for k in b}
    r = pd.DataFrame({k: g.normal(0.01 if k in short else 0.0, 0.001, 50) for k in sorted(every)} | {"SPY": 0.0, "top1": 9.0})
    c = L.compare(r, 1)
    assert c["החזקה קצרה"][0] == pytest.approx(1.0, abs=0.1) and c["החזקה קצרה"][1] > 20 and c["החזקה ארוכה"][0] < 0


def test_luck_is_called_noise_and_the_live_record_wins_in_the_end():
    assert L.trust((1.0, 1.5), None) == "רעש" and L.trust((1.0, 2.5), None) == "רמז" and L.trust((1.0, 4.0), None) == "חזק בסימולציה"
    assert L.trust((1.0, 4.0), (-1.0, -0.5)) == "נסתר בזמן אמת" and L.trust(None, (1.0, 3.5)) == "חזק"


def test_every_wanted_stock_is_followed_from_the_next_open(tmp_path):
    days = pd.bdate_range("2027-01-04", periods=30)
    names = [f"S{i}" for i in range(6)]
    close = pd.DataFrame({q: 100.0 * (1.01 if i < 3 else 1.0) ** np.arange(30) for i, q in enumerate(names)}, index=days)
    panel = type("P", (), {"sessions": days, "__getitem__": lambda self, k: pd.DataFrame(1.0, index=days, columns=names) if k == "factor" else close})()
    spy = pd.DataFrame({"open": 100.0, "close": 100.0, "factor": 1.0}, index=days)
    rows = [{"at": str(d.date()), "symbol": q, "over200": 0.1 if i < 3 else -0.1, "quarter": 1, "year": 1, "week": 0, "volume10": 1, "peak": -0.05, "vol": 0.3, "company": "" if i == 5 else 80} for d in days[:12] for i, q in enumerate(names)]
    pd.DataFrame(rows).to_csv(tmp_path / "facts.csv", index=False)
    assert L.follow(panel, spy, tmp_path, tmp_path) == 72 == L.follow(panel, spy, tmp_path, tmp_path)
    a = pd.read_csv(tmp_path / "after.csv")
    assert a["after5"][0] == pytest.approx(100 * (1.01 ** 4 - 1), abs=0.01) and a["after20"].notna().sum() == 60
    c = L.conditions(tmp_path, tmp_path)
    assert c["above200"][5][0] == pytest.approx(4.06, abs=0.01) and c["above200"][5][2] == 12 and "up3" not in c


def test_the_report_of_the_real_league():
    s = L.summary()
    assert "החזקה קצרה" in L.text(s) and json.dumps(s)


def test_a_bot_teaches_only_after_a_quarter_half_a_year_or_a_year(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"joined": {"dip-short": "2027-02-01"}}))
    days = [str(d.date()) for d in pd.bdate_range("2027-01-04", periods=252)]
    (few, a), (half, b), (year, c) = (L.ripe(tmp_path, days[:n]) for n in (62, 126, 252))
    assert not few and a["short"][0] == 0 and a["short"][2] == 63 - sum(d > "2027-02-01" for d in days[:62])
    assert {"dip-medium", "funds", "dip-short", "payday"} <= half and not half & {"dip-long", "january", "fear", "top1"}
    assert {"dip-long", "january", "fear", "top1"} <= year and c["long"][0] == c["long"][1]
    assert sum(v[1] for v in a.values()) == 83 and "dip-short" not in L.ripe(tmp_path, days[:70])[0]
