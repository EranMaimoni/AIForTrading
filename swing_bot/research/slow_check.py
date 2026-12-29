"""After the verdict: how solid is the long trend with monthly decisions? Exploratory."""
import numpy as np,pandas as pd,slow_rounds as s
from world_rounds import taxed
syms=s.P['syms']; A,B=s.A0,s.B0; avg=s.base(); x,ag,held=s.sim(s.T,s.mo)
y=pd.DataFrame({'Tm':x,'avg':avg,'SPY':s.SPY},s.d).loc[A:]; print((100*((1+y).groupby(y.index.year).prod()-1)).round(0).astype(int).T.to_string())
print('holding now',list(syms[held])[:30])
def line(n,z): e=s.diff(z,avg,A,B); f=s.diff(z,s.SPY,A,B); print('%-26s %.1f/%.0f minus avg %.1f t %.2f minus SPY %.1f t %.2f'%(n,*s.perf(z,A,B),5200*e.mean(),s.nw(e),5200*f.mean(),s.nw(f)))
line('Tm',x)
for k,kp in ((15,75),(20,100),(50,250),(100,300)): line(f'{k} stocks, keep {kp}',s.sim(s.T,s.mo,k,kp)[0])
def drop(js): p=s.T.copy(); p[np.isin(s.D.i,js)]=np.nan; return s.sim(p,s.mo)[0]
# contribution: names whose removal hurts the most, by their own return while held
W={}; 
prev=np.zeros(0,int)
import types
h_all=[]; 
def track():
    held=np.zeros(0,int); c=np.zeros(s.D.N)
    for q,w in enumerate(s.mo):
        a_=np.arange(s.D.start[w],s.D.start[w+1]); o=a_[np.argsort(-np.nan_to_num(s.T[a_],nan=-9),kind='stable')]; best=s.D.i[o[:150]]; stay=held[np.isin(held,best)]; new=[j for j in best if j not in set(stay)][:30-len(stay)]; held=np.r_[stay,new].astype(int); a=s.D.rows[w]+2; b=(s.D.rows[s.mo[q+1]]+2) if q+1<len(s.mo) else len(s.d); c[held]+=(np.prod(1+s.RET[a:b][:,held],0)-1)/30
    return c
c=track(); o=np.argsort(-c)[:10]; print('largest contributions, points',{syms[j]:round(100*c[j]) for j in o},'sum of all',round(100*c.sum())); line('without the best 3',drop(o[:3])); line('without the best 10',drop(o))
m=[s.sim(s.T,s.wk[k::4])[0] for k in range(4)]; print('other days of the month, CAGR',[round(s.perf(z,'2019-09-01',B)[0],1) for z in m],'SPY %.1f'%s.perf(s.SPY,'2019-09-01',B)[0])
