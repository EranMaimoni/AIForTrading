import pandas as pd, re

d = pd.read_csv("../data/symbols.csv", keep_default_na=False, na_values=[""], dtype={"act_symbol": str})
d["last_seen"] = pd.to_datetime(d.last_seen)
d = d[(d.is_etf != 1) & (d.is_test_issue != 1)].copy()
n = d.security_name.fillna("").str.lower()
s = d.act_symbol.fillna("")
bad = n.str.contains(
    r"warrant|\bunits?\b|\brights?\b|preferred|\bpreference\b|\bnotes?\b|debenture|\bpfd\b|%|perpetual|subordinated|\betn\b|exchange traded|exchange-traded|trust units|contingent value|when[- ]issued|when-distributed|convertible|tracking|index-linked|\bcvr\b|\bdue 20|senior|baby bond|certificates|strats|trups|corporate backed|depositary shares? each|1/\d+|interest in a share"
)
fund = n.str.contains(
    r"\bfund\b|municipal|closed[- ]end|income trust|term trust|\bcef\b|dividend and income|credit opportunities|muni\b|high income|floating rate"
)
symbad = s.str.contains(r"[\$\+\=\^\*]|\.(?:U|W|WS|R|V|WD|CL)$|\.WS|\-")  # preferred / warrant / unit suffixes in ACT convention
nas5 = (d.listing_exchange.isin(["Q", "NASDAQ"])) & (s.str.len() == 5) & (s.str[-1].isin(list("WURZ")))
d["kind"] = "common"
d.loc[fund, "kind"] = "fund"
d.loc[bad | symbad | nas5, "kind"] = "other"
print(d.kind.value_counts().to_dict())
print(d.listing_exchange.value_counts().to_dict())
cur = d[(d.kind == "common") & (d.last_seen >= "2026-12-15")]
dead = d[(d.kind == "common") & (d.last_seen < "2026-12-15")]
print("current", len(cur), "gone", len(dead))
print(cur.sample(12, random_state=1)[["act_symbol", "security_name"]].to_string())
print(d[d.kind == "other"].sample(12, random_state=2)[["act_symbol", "security_name"]].to_string())
cur.act_symbol.to_csv("../data/cur_syms.txt", index=False, header=False)
d.to_csv("../data/classified.csv", index=False)
