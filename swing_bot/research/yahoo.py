"""Yahoo daily chart downloader. Stores RAW (unadjusted) prices + adjustment factors."""

import time, requests, numpy as np, pandas as pd, threading

_local = threading.local()


def sess():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "Mozilla/5.0"
    return _local.s


def fetch(sym, p1="2010-01-01", p2="2026-12-30", tries=5):
    """-> (status, DataFrame[date index: o,h,l,c,v (split-adjusted), adj (div+split adj close), sf(split factor to raw)])"""
    a = int(pd.Timestamp(p1).timestamp())
    b = int(pd.Timestamp(p2).timestamp())
    err = ""
    for i in range(tries):
        try:
            r = sess().get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{sym.replace('.','-').replace('$','-P')}",
                params={"period1": a, "period2": b, "interval": "1d", "events": "div,splits"},
                timeout=25,
            )
            if r.status_code == 404:
                return "404", None
            if r.status_code == 429:
                time.sleep(20 * (i + 1))
                err = "429"
                continue
            j = r.json()["chart"]
            if not j.get("result"):
                return "empty", None
            j = j["result"][0]
            if "timestamp" not in j:
                return "nodata", None
            off = j["meta"].get("gmtoffset", -18000)
            idx = (pd.to_datetime(np.array(j["timestamp"]) + off, unit="s")).normalize()
            k = j["indicators"]["quote"][0]
            df = pd.DataFrame(
                {"o": k["open"], "h": k["high"], "l": k["low"], "c": k["close"], "v": k["volume"]}, index=idx, dtype="float64"
            )
            ac = j["indicators"].get("adjclose")
            df["adj"] = np.array(ac[0]["adjclose"], dtype="float64") if ac else df["c"]
            df = df[~df.index.duplicated(keep="first")].dropna(subset=["c"])
            sf = pd.Series(1.0, index=df.index)
            for s in (j.get("events", {}).get("splits") or {}).values():
                d = pd.Timestamp(s["date"] + off, unit="s").normalize()
                ratio = s["numerator"] / s["denominator"] if s["denominator"] else 1
                if ratio > 0:
                    sf[df.index < d] *= ratio
            df["sf"] = sf
            return "ok", df
        except Exception as e:
            err = repr(e)[:100]
            time.sleep(1.5 * (i + 1))
    return "err " + err, None
