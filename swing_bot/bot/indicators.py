"""Everything the scanner measures, computed for thousands of stocks at once.

All values at row t use information up to and including the close of session t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .prices import Panel


def wilder(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.ewm(alpha=1 / n, min_periods=n, adjust=False, ignore_na=True).mean()


def cost_per_side(median_dollar_volume: pd.Series | pd.DataFrame, tiers) -> pd.Series | pd.DataFrame:
    """Half spread + slippage as a fraction of price; `tiers` = [(minimum dollar volume, rate), ...]."""
    out = median_dollar_volume * 0 + tiers[-1][1]
    for floor, rate in sorted(tiers):
        out = out.where(~(median_dollar_volume >= floor), rate)
    return out


def snapshot(panel: Panel, session, cfg: dict) -> pd.DataFrame:
    """One row per stock with the indicators at the close of `session`."""
    u = cfg["universe"]
    upto = panel.sessions <= pd.Timestamp(session)
    quoted_close = panel["close"][upto]
    factor = panel["factor"][upto]
    close, high, low = quoted_close * factor, panel["high"][upto] * factor, panel["low"][upto] * factor
    traded = quoted_close.notna().iloc[-1]

    # Work on each stock's own trading days so a halted day does not shift the look-back.
    def nth_last(df: pd.DataFrame, n: int) -> pd.Series:
        v = df.to_numpy()
        ok = ~np.isnan(v)
        from_end = ok[::-1].cumsum(axis=0)[::-1]          # 1 on the last valid row, 2 on the one before...
        hit = ok & (from_end == n + 1)
        return pd.Series(np.where(hit.any(axis=0), np.where(hit, v, 0).sum(axis=0), np.nan), index=df.columns)

    def tail_mean(df: pd.DataFrame, n: int) -> pd.Series:
        v = df.to_numpy()
        ok = ~np.isnan(v)
        use = ok & (ok[::-1].cumsum(axis=0)[::-1] <= n)
        count = use.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return pd.Series(np.where(count == n, np.where(use, v, 0).sum(axis=0) / count, np.nan), index=df.columns)

    prev = close.ffill().shift(1)
    true_range = np.maximum(high, prev) - np.minimum(low, prev)
    true_range = true_range.where(close.notna())
    atr = wilder(true_range, 14).ffill().iloc[-1]

    scale = 1 / factor.ffill().iloc[-1]                   # adjusted units -> today's quoted dollars
    log_return = np.log(close.ffill()).diff().where(close.notna())
    out = pd.DataFrame({
        "price": quoted_close.ffill().iloc[-1],
        "atr": atr * scale,
        "sma200": tail_mean(close, 200) * scale,
        "bars": close.notna().sum(),
        "median_dollar_volume": panel["dollar_volume"][upto].tail(20).median(),
        "momentum": nth_last(close, 21) / nth_last(close, 252) - 1,
        "volatility": log_return.tail(63).std(ddof=0),
    })
    out["traded"] = traded
    out["liquid"] = (
        traded
        & (out["price"] >= u["min_price"])
        & (out["median_dollar_volume"] >= u["min_dollar_volume"])
        & (out["bars"] >= u["min_bars"])
    )
    liquid_volume = out["median_dollar_volume"].where(out["liquid"])
    out["liquidity_rank"] = liquid_volume.rank(ascending=False, method="first")
    out["risk_adjusted_momentum"] = out["momentum"] / out["volatility"]
    top = out["liquidity_rank"] <= cfg["momentum_group"]
    out["risk_adjusted_momentum_rank"] = out["risk_adjusted_momentum"].where(top).rank(pct=True)
    out["cost"] = cost_per_side(out["median_dollar_volume"], cfg["costs"]["tiers"])
    return out
