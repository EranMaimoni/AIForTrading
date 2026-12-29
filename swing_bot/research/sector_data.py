"""ETF history for the third protocol. Prints coverage only, no returns."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from yahoo import fetch
G={'sectors':'XLB XLE XLF XLI XLK XLP XLU XLV XLY XLRE XLC'.split(),
   'assets':'SPY IWM EFA EEM VNQ TLT IEF LQD HYG GLD DBC'.split(),
   'industries':'SMH IGV IBB XBI IHI XPH KRE KBE KIE IAI XHB ITB XRT IYT ITA XME XOP OIH GDX XAR IYZ'.split(),
   'other':['BIL','^IRX','^GSPC']}
S=sorted({s for v in G.values() for s in v})
with ThreadPoolExecutor(6) as x: R=dict(zip(S,x.map(lambda s:fetch(s,'1995-01-01','2026-12-29'),S)))
out={}
for s,(st,d) in R.items():
    if d is None: print('failed',s,st); continue
    d=d[d.index<='2026-12-28']; k=d.adj/d.c; out[s]=pd.DataFrame({'o':d.o*k,'h':d.h*k,'l':d.l*k,'c':d.adj,'dv':d.c*d.v})
P=pd.concat(out,axis=1); P=P[P['SPY']['c'].notna()] if ('SPY','c') in P.columns else P; P.to_pickle('../data/etf_panel.pkl')
r=P.xs('c',axis=1,level=1); q=r.pct_change(fill_method=None)
for g,v in G.items(): print(g,[(s,str(r[s].first_valid_index().date())) for s in v if s in r])
print('rows',len(P),P.index[0].date(),P.index[-1].date()); big=q.drop(columns=['^IRX'],errors='ignore').stack(); big=big[big.abs()>.2]; print('daily moves above 20%',[(s,str(d.date()),round(v,2)) for (d,s),v in big.items()])
miss=r.apply(lambda c:c[c.first_valid_index():].isna().sum()); print('missing days',miss[miss>0].to_dict())
