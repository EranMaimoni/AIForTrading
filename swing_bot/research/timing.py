"""dynamic exposure to the index itself, 1999-2026, weekly decision, next-day execution at the open approximated by the next close, T-bill interest when out"""
import numpy as np,pandas as pd; from dec import decision_mask
a,b=pd.read_pickle('../data/index_old.pkl'),pd.read_pickle('../data/index.pkl'); d0=pd.Timestamp('2010-01-04')
def j(s,c='adj'):
    x,y=a[s][c],b[s][c]; y=y[y.index>=d0]; k=(y.iloc[0]/x[d0]) if c=='adj' and s=='SPY' else 1; x=x[x.index<d0]*k; return pd.concat([x,y])
spy=j('SPY'); irx=j('^IRX','c').reindex(spy.index).ffill()/100; r=spy.pct_change().fillna(0); rf=irx.shift(1).fillna(0)/252; dec=pd.Series(decision_mask(spy.index),spy.index); ma=spy.rolling(200).mean(); vol=np.log(spy).diff().rolling(63).std()*252**.5
def path(sig,cost=0.0003):
    w=sig.where(dec).ffill().shift(2).fillna(0); return w*r+(1-w)*rf-cost*w.diff().abs().fillna(0),w
S={'hold':path(pd.Series(1.0,spy.index)),'above the 200-day average':path((spy>ma).astype(float)),'exposure 15%/volatility, max 1':path((0.15/vol).clip(upper=1)),'12-month return above T-bills':path((spy.pct_change(252)>irx).astype(float))}
rows=[]
for n,(x,w) in S.items():
    r_={'rule':n}
    for t,(p,q) in {'1999-05':(1999,2005),'2006-12':(2006,2012),'2013-19':(2013,2019),'2020-26':(2020,2026),'all':(1999,2026)}.items():
        y=x[(x.index.year>=p)&(x.index.year<=q)]; e=(1+y).cumprod(); r_[t]=f'{100*(e.iloc[-1]**(252/len(y))-1):.1f}/{100*(e/e.cummax().clip(lower=1)-1).min():.0f}'
    y=x[x.index.year>=1999]; f=rf[x.index.year>=1999]; r_['sharpe']=round((y-f).mean()/(y-f).std()*252**.5,2); r_['invested']=round(w[x.index.year>=1999].mean(),2); rows.append(r_)
print('CAGR / max drawdown'); print(pd.DataFrame(rows).to_string(index=False))
