"""Which big ranked stocks of the past are missing from the price panel? Top 1000 by dollar volume among ranked tickers, straight from the full DoltHub table."""
import numpy as np,pandas as pd
z=np.load('../data/panel_info.npz',allow_pickle=True); syms=z['syms']; V=z['valid']; dates=pd.DatetimeIndex(z['dates']); si={s:k for k,s in enumerate(syms)}; import json; COL=json.load(open('../data/columns.json'))
rk=pd.read_parquet('../data/rank_all.parquet'); days=np.array(sorted(rk.date.unique())); probe=[d for d in dates[250::60]]; want=set(str(d.date()) for d in probe); out=[]
for c in pd.read_csv('../data/csv/ohlcv.csv',usecols=['date','act_symbol','close','volume'],dtype={'act_symbol':str},keep_default_na=False,na_values=[''],chunksize=4_000_000): out.append(c[c.date.isin(want)])
o=pd.concat(out); o['dv']=pd.to_numeric(o.close,errors='coerce')*pd.to_numeric(o.volume,errors='coerce'); o['close']=pd.to_numeric(o.close,errors='coerce'); g=dict(list(o.groupby('date'))); miss={}
for d in probe:
    k=np.searchsorted(days,np.datetime64(d))-1
    if k<0 or str(d.date()) not in g: continue
    names=set(rk[rk.date==days[k]].act_symbol); h=g[str(d.date())]; h=h[h.act_symbol.isin(names)&(h.close>=5)].nlargest(1000,'dv'); t=dates.get_loc(d); bad=[(s,round(v/1e6)) for s,v in zip(h.act_symbol,h.dv) if not any(x in si and V[t,si[x]] for x in COL.get(s,()))]
    print(d.date(),'in table',len(h),'missing from the panel',len(bad),bad[:5])
    for s,_ in bad: miss[s]=miss.get(s,0)+1
print(len(miss),'names ever missing',sorted(miss.items(),key=lambda x:-x[1])[:40])
