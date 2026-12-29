"""The information strategy: only facts that were already public, and no trap around splits or reports."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot import company  # noqa: E402
from bot.company import SIGNALS, Facts, measure, newest, reports  # noqa: E402
from bot.dynamic import Market  # noqa: E402
from tests.test_dynamic import DAYS, NAMES, market  # noqa: E402

D = pd.Timestamp
Q3, Q4, FY = D("2026-09-30"), D("2026-12-31"), D("2027-12-31")


def facts(**change):
    f = lambda c: pd.DataFrame({"symbol": NAMES[:3], "end": FY, "consensus": c, "recent": [x + 0.1 for x in c]})
    base = dict(rank={s: 0 for s in NAMES}, years={0: f([5.0, 5.0, 5.0]), 4: f([4.0, 5.0, 6.0])}, sales={0: f([110.0, 100.0, 90.0]), 12: f([100.0] * 3)},
                quarters={D("2027-01-24"): {NAMES[0]: Q3}, D("2027-01-31"): {NAMES[0]: Q4}}, results={(NAMES[0], Q3): 0.5},
                options={NAMES[0]: 0.5}, day=D("2027-01-31"), years_day={0: D("2027-01-31"), 4: D("2027-01-03")})
    return Facts(**base | change)


def table(session="2027-02-02", f=None, splits=None):
    m = Market(*market(), 5)
    who = np.arange(5)
    return m, pd.DataFrame(measure(m, m.row(session), f or facts(), who, splits), index=m.symbols[who], columns=list(SIGNALS))


def test_values_by_hand():
    m, x = table()
    t, a = m.row("2027-02-02"), NAMES[0]
    price = m.quoted[t, 0]
    assert np.allclose(x["rev4"][:3], np.array([1.0, 0.0, -1.0]) / m.quoted[t, :3]) and np.isnan(x["rev4"].iloc[4])
    assert np.allclose(x["sales12"][:3], [0.1, 0.0, -0.1]) and np.isclose(x.loc[a, "surprise"], 0.5 / price)
    move = m.last[m.row("2027-01-31"), 0] / m.last[m.row("2027-01-24"), 0] - m.spy[m.row("2027-01-31")] / m.spy[m.row("2027-01-24")]
    assert np.isclose(x.loc[a, "reaction"], move) and np.isclose(x.loc[a, "cheapvol"], np.log(2)) and x["rev12"].isna().all()


def test_a_report_counts_for_twelve_decisions():
    f = facts(quarters={D("2026-11-01"): {NAMES[0]: Q3}, D("2026-11-08"): {NAMES[0]: Q4}})
    seen = [np.isfinite(table(str(d.date()), f)[1].loc[NAMES[0], "reaction"]) for d in pd.date_range("2026-11-10", periods=14, freq="7D")]
    assert seen == [True] * 12 + [False] * 2


def test_the_same_report_is_expected_a_year_later():
    f = facts(quarters={D("2026-02-22"): {NAMES[0]: Q3}, D("2026-03-01"): {NAMES[0]: Q4}})
    assert table("2027-02-02", f)[1].loc[NAMES[0], "soon"] == 1 and table("2027-01-12", f)[1].loc[NAMES[0], "soon"] == 0
    assert table("2027-03-02", f)[1].loc[NAMES[0], "soon"] == 0


def test_a_split_does_not_look_like_a_worse_forecast():
    splits = np.ones((len(DAYS), len(NAMES)))
    splits[DAYS.get_loc(D("2027-01-20")), 2] = 2
    x = table(splits=splits)[1]
    assert np.isnan(x["rev4"].iloc[2]) and np.isfinite(x["rev4"].iloc[0])


def test_only_older_and_fresh_snapshots():
    days = [D("2027-01-17"), D("2027-01-24"), D("2027-01-26")]
    assert newest(days, "2027-01-26") == D("2027-01-24") and newest(days, "2027-02-10") is None


def test_a_skipped_snapshot_is_not_a_report():
    assert reports({D("2027-01-03"): {"A": Q3}, D("2027-02-07"): {"A": Q4}}) == []          # more than three weeks apart
    assert len(reports({D("2027-01-03"): {"A": Q3}, D("2027-01-10"): {"A": Q4}})) == 1


def test_the_future_changes_nothing():
    p, spy = market()
    m = Market(p, spy, 5)
    before = company.score(m, "2027-02-02", facts())
    t = p.sessions.get_loc(D("2027-02-02"))
    for k in ("open", "high", "low", "close", "dollar_volume"):
        p.values[k][t + 1 :] *= 3
    after = company.score(Market(p, spy, 5), "2027-02-02", facts())
    pd.testing.assert_series_equal(before, after)
