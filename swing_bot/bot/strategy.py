"""Turns the market snapshot of one weekly decision into an ordered list of candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pool(snap: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Stocks that pass every filter named in `spec`."""
    ok = snap["liquid"] & snap["atr"].gt(0)
    if spec.get("top_liquid"):
        ok &= snap["liquidity_rank"] <= spec["top_liquid"]
    if spec.get("strong_buy"):
        ok &= snap["strong_buy"]
    return snap[ok]


def ranked(snap: pd.DataFrame, spec: dict) -> list[str]:
    """Best candidate first; a stock without a score is not a candidate."""
    p = pool(snap, spec).dropna(subset=spec["rank_by"])
    return p.sort_values(spec["rank_by"], ascending=False, kind="stable").index.tolist()


def shuffled(snap: pd.DataFrame, spec: dict, seed: int, session: str) -> list[str]:
    """Random order of the pool, reproducible from (seed, date)."""
    names = pool(snap, spec).index.sort_values().to_numpy()
    return np.random.default_rng([seed, int(session.replace("-", ""))]).permutation(names).tolist()
