"""Price parsing (splits, dividends) and indicators: right values, no look-ahead."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot.indicators import snapshot  # noqa: E402
from bot.prices import FIELDS, Panel, parse  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text())


def test_parse_undoes_yahoo_split_adjustment():
    ts = [int(pd.Timestamp(f"2026-03-0{d} 14:30").timestamp()) for d in (2, 3, 4)]
    # quoted 100, 100, then a 2:1 split: 50. Yahoo reports everything in post-split units. $1 dividend (pre-split) on the 3rd.
    j = {"meta": {"gmtoffset": -18000}, "timestamp": ts,
         "events": {"splits": {"x": {"date": ts[2], "numerator": 2, "denominator": 1}}, "dividends": {"y": {"date": ts[1], "amount": 0.5}}},
         "indicators": {"quote": [{"open": [50, 50, 50], "high": [51, 51, 51], "low": [49, 49, 49], "close": [50, 50, 50], "volume": [2000, 2000, 2000]}],
                        "adjclose": [{"adjclose": [49.5, 50, 50]}]}}
    f = parse(j)
    assert f.close.tolist() == [100, 100, 50] and f.split.tolist() == [1, 1, 2] and f.dividend.tolist() == [0, 1.0, 0]
    assert f.dollar_volume.tolist() == [100000] * 3 and (f.close * f.factor).tolist() == pytest.approx([49.5, 50, 50])


def panel(days=300, seed=0):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=days)
    frames = {}
    for k, s in enumerate(["BIG", "MID", "SMALL", "CHEAP", "YOUNG"]):
        c = (3 if s == "CHEAP" else 50) * np.exp(np.cumsum(r.normal(0, 0.01 * (k + 1), days)) * (s != "CHEAP"))
        f = pd.DataFrame({"open": c, "high": c * 1.02, "low": c * 0.98, "close": c}, index=idx)
        f["factor"], f["split"], f["dividend"], f["dollar_volume"] = 1.0, 1.0, 0.0, {"BIG": 3e8, "MID": 6e7, "SMALL": 5e6}.get(s, 2.5e7)
        frames[s] = f[list(FIELDS)].iloc[-100:] if s == "YOUNG" else f[list(FIELDS)]
    return Panel(frames, idx)


def test_filters_ranks_and_costs():
    p = panel()
    s = snapshot(p, p.sessions[-1], CFG)
    assert s.index[s.liquid].tolist() == ["BIG", "MID"] and s.liquidity_rank["BIG"] == 1 and s.liquidity_rank["MID"] == 2
    assert s.cost["BIG"] == 0.0005 and s.cost["MID"] == 0.001 and s.cost["CHEAP"] == 0.0015 and s.cost["SMALL"] == 0.0025
    assert s.calmness["BIG"] > s.calmness["MID"]


def test_atr_is_wilders():
    p = panel()
    f = p["high"]["BIG"], p["low"]["BIG"], p["close"]["BIG"]
    tr = np.maximum(f[0], f[2].shift(1)) - np.minimum(f[1], f[2].shift(1))
    a = tr.iloc[1:15].mean()
    for x in tr.iloc[15:]:
        a += (x - a) / 14
    assert snapshot(p, p.sessions[-1], CFG).atr["BIG"] == pytest.approx(a, rel=1e-6)


def test_no_look_ahead():
    p, q = panel(), panel()
    day = p.sessions[-20]
    for f in FIELDS:
        q.values[f][-19:] = 12345.0
    pd.testing.assert_frame_equal(snapshot(p, day, CFG), snapshot(q, day, CFG))


def test_a_split_that_yahoo_has_not_applied_to_older_prices():
    """The older prices are still the quoted ones: they must not be multiplied again, and the return over the split is normal."""
    day = lambda d: int(pd.Timestamp(d + " 14:30").timestamp())
    days = ["2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17"]

    def chart(prices):
        q = {k: list(prices) for k in ("open", "high", "low", "close")} | {"volume": [1000] * 4}
        return {"meta": {"gmtoffset": -18000}, "timestamp": [day(d) for d in days], "indicators": {"quote": [q], "adjclose": [{"adjclose": list(prices)}]},
                "events": {"splits": {"x": {"date": day("2026-11-16"), "numerator": 4, "denominator": 1}}}}

    for prices in ([80.0, 79.0, 19.5, 19.0], [20.0, 19.75, 19.5, 19.0]):          # not adjusted, adjusted
        f = parse(chart(prices))
        assert f["close"].round(2).tolist() == [80.0, 79.0, 19.5, 19.0] and f["split"].tolist() == [1, 1, 4, 1]
        assert (f["close"] * f["factor"]).round(3).tolist() == [20.0, 19.75, 19.5, 19.0]
