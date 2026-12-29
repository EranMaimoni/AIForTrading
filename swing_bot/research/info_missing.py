"""Ranked companies that my name filter threw away (when-issued labels, common units, ADRs, tickers used again by an ETF).
A Zacks rank exists only for ordinary companies, so the ranking table itself is the better filter."""
import numpy as np,pandas as pd
rk=pd.read_parquet('../data/rank_all.parquet'); R=rk.groupby('act_symbol').date.agg(['min','max','size']); z=np.load('../data/panel.npz',allow_pickle=True); have=set(z['syms'])|set(pd.read_csv('../data/dead.csv',keep_default_na=False).sym)
rn=pd.read_csv('../data/renames.csv',keep_default_na=False); ren=set(rn.iloc[:,0]); cand=set(R.index[R['size']>=4])
out=[]
for c in pd.read_csv('../data/csv/ohlcv.csv',usecols=['date','act_symbol','close','volume'],dtype={'act_symbol':str},keep_default_na=False,na_values=[''],chunksize=4_000_000):
    c=c[(c.date>='2016-11-01')&c.act_symbol.isin(cand)]; c['dv']=pd.to_numeric(c.close,errors='coerce')*pd.to_numeric(c.volume,errors='coerce'); out.append(c[['date','act_symbol','dv']])
o=pd.concat(out); o['date']=pd.to_datetime(o.date); a=o.act_symbol.map(R['min']); b=o.act_symbol.map(R['max']); q=o[(o.date>=a)&(o.date<=b+pd.Timedelta(days=10))]
# how large was each company while it was ranked, month by month?
m=q.groupby(['act_symbol',q.date.dt.to_period('M')]).dv.median(); big=m.groupby(level=0).max(); print('ranked tickers',len(cand),'with prices',len(big))
V=np.isfinite(z['c']); dates=pd.DatetimeIndex(z['dates']); si={s:k for k,s in enumerate(z['syms'])}; miss=[]
for s,v in big[big>=5e6].items():
    lo,hi=R.loc[s,'min'],R.loc[s,'max']; k=(dates>=lo)&(dates<=hi); r=dict(zip(rn.iloc[:,0],rn.iloc[:,1])).get(s)
    cov=max([V[k,si[x]].mean() if x in si and k.any() else 0 for x in (s,r)]); dead_ok=s in have and s not in si
    if cov<0.8 and not dead_ok: miss.append((s,lo.date(),hi.date(),round(v/1e6,1),round(cov,2)))
miss=pd.DataFrame(miss,columns=['sym','first','last','mdv','covered']); miss.to_csv('../data/missing.csv',index=False); print('missing',len(miss),'of which still ranked now',int((pd.to_datetime(miss['last'])>='2026-12-01').sum())); print(miss.sort_values('mdv',ascending=False).head(60).to_string())
