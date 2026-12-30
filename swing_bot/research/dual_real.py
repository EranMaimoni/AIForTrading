import pickle,numpy as np,pandas as pd,io,contextlib,requests
from concurrent.futures import ThreadPoolExecutor
with contextlib.redirect_stdout(io.StringIO()):
    import dual_rounds as m
from rounds import nw
G=m.G; cal=m.cal; half=m.half; S=sorted(G[G.d>='2025-01-01'].s.unique())
def get(s,iv,rg):
    r=requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}.TA',params=dict(range=rg,interval=iv),headers={'User-Agent':'Mozilla/5.0'},timeout=25)
    if r.status_code!=200: return None
    j=r.json()['chart']['result'][0]; q=j['indicators']['quote'][0]; return pd.DataFrame({k:q[k] for k in('open','high','low','close','volume')},index=pd.to_datetime(j['timestamp'],unit='s')+pd.Timedelta(seconds=j['meta']['gmtoffset']),dtype=float).dropna(subset=['close'])
# exploratory: buy at the first price that comes with real volume instead of the daily "open"
e=lambda x:'%+.2f%% (t %.1f, n %d)'%(100*x.mean(),x.mean()/x.std()*len(x)**.5,len(x))
for iv,rg in(('5m','60d'),('60m','730d')):
    F=dict(zip(S,ThreadPoolExecutor(6).map(lambda s:get(s,iv,rg),S))); rows=[]
    for s,f in F.items():
        if f is None: continue
        g=G[G.s==s].set_index('d'); a=m.O[s][0]
        for d,x in f.groupby(f.index.normalize()):
            if d not in g.index: continue
            v=x[x.volume>0]
            if v.empty: continue
            par=a.open[d]/(1+g.gap[d]); b=v.iloc[0]; k=1 if len(v)>1 else 0
            rows.append(dict(s=s,d=d,gap=g.gap[d],day=g.day[d],zero=x.volume.iloc[0]==0,p=b.open,gapv=b.open/par-1,rest=a.close[d]/b.open-1,at=v.index[0].strftime('%H:%M'),traded=x.low[x.volume>0].min()<=a.open[d]*1.0005,flat=x.open.iloc[0]==x.high.iloc[0]==x.low.iloc[0]==x.close.iloc[0]))
    R=pd.DataFrame(rows); B=R[R.gap<-.005]; C=R[R.gapv<-.005]
    print(iv,'| first bar has no volume: %.0f%% of days, all four prices equal in it %.0f%%'%(100*R.zero.mean(),100*R.flat.mean()),'| first real volume at',R['at'].value_counts().head(3).to_dict())
    print('  as tested (daily open)               ',e(B.day)); print('  same days, bought at the first price with volume',e(B.rest)); print('  still 0.5%+ under parity at the first price with volume',e(C.rest)); print('  the price of the "open" was seen again later with volume: %.0f%% of the buys'%(100*B.traded.mean()))
    print('  above parity by 0.5%+ at the first price with volume, to the close',e(R.rest[R.gapv>.005]),'| all',e(R.rest)); print('  minus the other dual-listed the same day',e((C.rest-R.groupby('d').rest.transform('mean')[C.index])))
