"""Five large equity indexes with dividends, as far back as possible. Coverage only, no returns."""
import pandas as pd
from yahoo import fetch
out={}
for s in ['VFINX','^NDX','QQQ','VEURX','VPACX','VEIEX','ACWI','SPY','^IRX']:
    st,d=fetch(s,'1990-01-01','2026-12-29'); 
    if d is None: print(s,st); continue
    out[s]=d.adj[d.index<='2026-12-28']; r=out[s].pct_change(); print(s,d.index[0].date(),d.index[-1].date(),len(d),'dividends adjusted' if abs(d.adj.iloc[0]/d.c.iloc[0]-1)>.01 else 'price only','moves above 15%:',[(str(k.date()),round(v,2)) for k,v in r[r.abs()>.15].items()][:6] if s!='^IRX' else '')
P=pd.DataFrame(out); P=P[P.VFINX.notna()&P['^IRX'].ffill().notna()]; P.to_pickle('../data/world.pkl'); print(len(P),P.index[0].date(),P.isna().sum().to_dict()); a=P.loc['2010':]; print('daily correlation VFINX-SPY',round(a.VFINX.pct_change().corr(a.SPY.pct_change()),4))
