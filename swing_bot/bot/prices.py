"""Daily prices from Yahoo's public chart endpoint (no API key).

Two price scales are kept side by side:
* the price that was really quoted that day (`open`, `high`, `low`, `close`) - the paper
  broker works in these units, exactly like a real account;
* `factor` - multiply a quoted price by it to get the total-return adjusted price
  (splits and dividends), which is what the indicators need.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"
FIELDS = ("open", "high", "low", "close", "factor", "split", "dividend", "dollar_volume")
_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "Mozilla/5.0"
    return _local.s


def fetch(symbol: str, start: str, end: str, tries: int = 5) -> pd.DataFrame | None:
    """Daily bars for one symbol (both dates inclusive), or None when Yahoo has no data."""
    params = {
        "period1": int(pd.Timestamp(start).timestamp()),
        "period2": int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp()),
        "interval": "1d",
        "events": "div,splits",
    }
    for attempt in range(tries):
        try:
            r = _session().get(URL.format(symbol if symbol.endswith(".TA") else symbol.replace(".", "-")), params=params, timeout=25)
            if r.status_code in (400, 404):
                return None
            if r.status_code == 429:
                time.sleep(20 * (attempt + 1))
                continue
            r.raise_for_status()
            result = r.json()["chart"].get("result")
            return parse(result[0]) if result and "timestamp" in result[0] else None
        except (requests.RequestException, ValueError, KeyError):
            time.sleep(1.5 * (attempt + 1))
    raise ConnectionError(f"Yahoo did not answer for {symbol}")


def parse(j: dict) -> pd.DataFrame | None:
    """Convert one chart result. Yahoo's own OHLC are split-adjusted, so splits are undone here."""
    offset = j["meta"].get("gmtoffset", -18000)

    def day(ts) -> pd.Timestamp:
        return pd.Timestamp(ts + offset, unit="s").normalize()

    idx = pd.to_datetime(np.array(j["timestamp"]) + offset, unit="s").normalize()
    q = j["indicators"]["quote"][0]
    if not q:
        return None
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")}, index=idx, dtype="float64")
    adj = j["indicators"].get("adjclose")
    df["adj"] = np.array(adj[0]["adjclose"], dtype="float64") if adj else df["close"]
    df = df[~df.index.duplicated(keep="first")].dropna(subset=["open", "high", "low", "close", "adj"])
    df = df[(df[["open", "high", "low", "close", "adj"]] > 0).all(axis=1)]
    if df.empty:
        return None

    events = j.get("events", {})
    later_splits = pd.Series(1.0, index=df.index)   # product of the splits that came after each day
    split = pd.Series(1.0, index=df.index)
    for s in (events.get("splits") or {}).values():
        if s.get("numerator") and s.get("denominator"):
            ratio, d = s["numerator"] / s["denominator"], day(s["date"])
            older, on = df.index < d, df.index[df.index >= d]
            if len(on) and older.any() and abs(np.log(ratio)) > 0.35:
                jump = np.log(df["open"][on[0]] / df["close"][older].iloc[-1])
                if abs(jump + np.log(ratio)) < 0.25 * abs(np.log(ratio)):      # Yahoo knows the split but has not adjusted the older prices yet
                    df.loc[older, "adj"] /= ratio
                    split[on[0]] *= ratio
                    continue
            later_splits[older] *= ratio
            if len(on):
                split[on[0]] *= ratio
    dividend = pd.Series(0.0, index=df.index)
    for v in (events.get("dividends") or {}).values():
        on = df.index[df.index >= day(v["date"])]
        if v.get("amount") and len(on):
            dividend[on[0]] += v["amount"]

    px = df[["open", "high", "low", "close"]].mul(later_splits, axis=0)
    out = px.copy()
    out["high"] = px[["open", "high", "close"]].max(axis=1)
    out["low"] = px[["open", "low", "close"]].min(axis=1)
    out["factor"] = df["adj"] / px["close"]
    out["split"] = split
    out["dividend"] = dividend * later_splits
    out["dollar_volume"] = df["close"] * df["volume"].fillna(0)
    return out[list(FIELDS)]


class Panel:
    """Aligned [session x symbol] tables for every field, restricted to real trading days."""

    def __init__(self, frames: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex):
        self.sessions = pd.DatetimeIndex(sessions)
        self.symbols = sorted(frames)
        self._row = {d: k for k, d in enumerate(self.sessions)}
        self._col = {s: k for k, s in enumerate(self.symbols)}
        shape = (len(self.sessions), len(self.symbols))
        self.values = {f: np.full(shape, np.nan) for f in FIELDS}
        for s, k in self._col.items():
            rows = self.sessions.get_indexer(frames[s].index)
            for f in FIELDS:
                self.values[f][rows[rows >= 0], k] = frames[s][f].to_numpy()[rows >= 0]

    def __getitem__(self, field: str) -> pd.DataFrame:
        return pd.DataFrame(self.values[field], index=self.sessions, columns=self.symbols)

    def bar(self, symbol: str, session) -> dict | None:
        """The day's quoted bar, or None when the stock did not trade."""
        r, c = self._row[pd.Timestamp(session)], self._col.get(symbol)
        if c is None or np.isnan(self.values["close"][r, c]):
            return None
        return {f: float(self.values[f][r, c]) for f in FIELDS}


def load_panel(symbols, start: str, end: str, workers: int = 6, benchmark: str = "SPY"):
    """Download `symbols`; returns (panel, benchmark bars, symbols that could not be downloaded)."""
    spy = fetch(benchmark, start, end)
    if spy is None:
        raise ConnectionError("no benchmark data")
    spy = spy[spy.index <= pd.Timestamp(end)]
    frames, failed = {}, []

    def one(s):
        try:
            return s, fetch(s, start, end), False
        except ConnectionError:
            return s, None, True

    with ThreadPoolExecutor(workers) as pool:
        for s, df, error in pool.map(one, symbols):
            if error:
                failed.append(s)
            elif df is not None:
                frames[s] = df
    return Panel(frames, spy.index), spy, failed
