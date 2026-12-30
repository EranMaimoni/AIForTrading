"""Protocol 18a: buy a dual-listed stock at the Tel Aviv open when it is below the New York close, sell at the close."""
import pickle,numpy as np,pandas as pd
from rounds import nw
O,fx=pickle.load(open('../data/dual.pkl','rb')); fx=fx.close; R=[]
for s,(a,b) in O.items():
    prev=pd.Series(b.close.values,index=b.index+pd.Timedelta(days=1)); usd=pd.Series(fx.values,index=fx.index+pd.Timedelta(days=1)); par=prev.reindex(prev.index.union(a.index)).ffill(limit=4).reindex(a.index)*usd.reindex(usd.index.union(a.index)).ffill(limit=4).reindex(a.index)*100
    q=a.close/par; med=q.rolling(60,min_periods=30).median().shift(); liq=(a.dollar_volume/100).rolling(250,min_periods=100).median().shift(); d=pd.DataFrame(dict(s=s,gap=a.open/par-1,day=a.close/a.open-1,move=par/a.close.shift()-1,stale=a.open==a.close.shift(),ok=med.between(.9,1.1)&(liq>=5e6))); R.append(d.rename_axis('d').reset_index())
T=pd.concat(R).dropna(); T=T[T.ok&(T.gap.abs()<.15)]; print('days with a usable price',len(T),'stale opens %.0f%%'%(100*T.stale.mean()),'stocks',T.s.nunique(),T.d.min().date(),T.d.max().date()); cal=pd.DatetimeIndex(sorted(T.d.unique())); half=cal[len(cal)//2]
def run(x,cost,T):
    h=T[T.gap<-x]; n=h.groupby('d').s.transform('count'); w=np.minimum(1/n,.25); return (w*(h.day-2*cost)).groupby(h.d).sum().reindex(cal).fillna(0),h
yr=lambda r:(100*((1+r).prod()**(250/len(r))-1),100*((1+r).cumprod()/(1+r).cumprod().cummax()-1).min()); G=T[~T.stale]
for c in(.0015,.0005):
    for x in(.005,.01,.02):
        r,h=run(x,c,G); a,b=r[r.index<half],r[r.index>=half]; print('cost %.2f%% x %.1f%%'%(100*c,100*x),'| build %.1f/%.0f t %.2f | locked %.1f/%.0f t %.2f |'%(*yr(a),nw(a.values),*yr(b),nw(b.values)),'trades a year build %.0f locked %.0f, gross a trade build %.2f%% locked %.2f%%'%((h.d<half).sum()/len(a)*250,(h.d>=half).sum()/len(b)*250,100*h.day[h.d<half].mean(),100*h.day[h.d>=half].mean()))
print('half starts',half.date()); g=pd.cut(G.gap,[-.15,-.02,-.01,-.005,0,.005,.01,.02,.15]); print((100*G.assign(p=np.where(G.d<half,'build','locked')).groupby([g,'p']).day.agg(['mean','count']).unstack()).round(2).to_string()); r,h=run(.01,.0015,T[T.stale]); print('the discarded stale opens, x 1%%: gross a trade %.2f%%, %d trades'%(100*h.day.mean(),len(h)))
