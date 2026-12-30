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
for iv,rg in(('5m','60d'),('60m','730d')):
    F=dict(zip(S,ThreadPoolExecutor(6).map(lambda s:get(s,iv,rg),S))); rows=[]
    for s,f in F.items():
        if f is None: continue
        g=G[G.s==s].set_index('d'); a=m.O[s][0]
        for d,x in f.groupby(f.index.normalize()):
            if d not in g.index: continue
            o=a.open[d]; c=a.close[d]; rows.append(dict(s=s,d=d,gap=g.gap[d],day=g.day[d],first=x.index[0].strftime('%H:%M'),io=x.open.iloc[0]/o-1,c1=x.close.iloc[0]/o-1,c3=x.close.iloc[min(2,len(x)-1)]/o-1,h1=x.high.iloc[0]/o-1,l1=x.low.iloc[0]/o-1,v1=x.volume.iloc[0]*o/100,vday=x.volume.sum()*o/100,last=x.close.iloc[-1]/c-1))
    R=pd.DataFrame(rows); B=R[R.gap<-.005]; print(iv,'days',R.d.nunique(),'rows',len(R),'buys',len(B),'| first bar at',R['first'].value_counts().head(3).to_dict()); print('  daily open equals the first intraday open: %.0f%% (within 0.1%%), median abs difference %.3f%%'%(100*(R.io.abs()<.001).mean(),100*R.io.abs().median()),'| last bar against the close, median abs %.2f%%'%(100*R['last'].abs().median()))
    e=lambda x:'%.2f%% (t %.1f)'%(100*x.mean(),x.mean()/x.std()*len(x)**.5)
    print('  buys: open to close',e(B.day),'| price after the first bar against the open',e(B.c1),'| after three bars',e(B.c3),'| bought at the end of the first bar',e((1+B.day)/(1+B.c1)-1),'| after three',e((1+B.day)/(1+B.c3)-1)); print('  buys where the first intraday open confirms the daily open:',e(B.day[B.io.abs()<.001]),len(B[B.io.abs()<.001]),'| money traded in the first bar, median ILS %.0fK, day %.1fM'%(B.v1.median()/1e3,B.vday.median()/1e6))
H=G[G.gap<-.005]; el=G.groupby('d').s.count(); print('stocks eligible a day, locked median',el[el.index>=half].median())
def show(t,w,c,H=H): x=(w*(H.day-2*c)).groupby(H.d).sum().reindex(cal).fillna(0); a,b=x[x.index<half],x[x.index>=half]; print(f'  {t:52}','cost %.2f%% build %5.1f t %5.2f | locked %5.1f/%4.0f t %5.2f'%(100*c,m.yr(a)[0],nw(a.values),*m.yr(b),nw(b.values)))
N=H.groupby('d').s.transform('count')
for c in(.0006,.00085):
    show('sees the auction price, up to 25% a stock',np.minimum(1/N,.25),c); show('orders on all stocks, no credit (1/eligible each)',1/H.d.map(el),c); K=H.assign(r=H.groupby('d').gap.rank()); show('sees the auction, up to 10% a stock',np.minimum(1/N,.10),c)
