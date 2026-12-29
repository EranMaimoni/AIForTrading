"""Fifth protocol: 40 country funds and the S&P 500, the strongest or weakest few, or all of them."""
import numpy as np,pandas as pd
import world_rounds as w
from rounds import nw
C=pd.read_pickle('../data/country.pkl'); fx=C['ILS=X'].reindex(w.DATES).ffill(); C=C.drop(columns=[c for c in C if '=' in c or '^' in c]).reindex(w.DATES).ffill(); C['US']=(1+pd.Series(w.SPX,w.DATES)).cumprod()
R=C.pct_change(fill_method=None); r=R.fillna(0).values; n=len(C.columns); m=lambda a:C/C.shift(a)-1; rk=lambda x:x.rank(axis=1,pct=True)
ok=C.shift(252).notna().values; W12=m(252).values; W6=m(126).where(ok).values; WA=sum(rk(m(a).where(ok)) for a in(21,63,126,252)).values; L3=-m(756).values; iv=1/R.rolling(126).std().where(ok).values; up=(C>C.rolling(200).mean()).values; COST=.001
def top(x,k): v=np.zeros(n); g=np.flatnonzero(np.isfinite(x)); g=g[np.argsort(-x[g],kind='stable')][:k]; v[g]=1/max(1,len(g)); return v
full=lambda x:np.nan_to_num(x)/np.nansum(x)
RULES={'W12x1':lambda t:top(W12[t],1),'W12x3':lambda t:top(W12[t],3),'W12x5':lambda t:top(W12[t],5),'W6x3':lambda t:top(W6[t],3),'WAx3':lambda t:top(WA[t],3),'WAx5':lambda t:top(WA[t],5),'C3x3':lambda t:top(L3[t] if np.isfinite(L3[t]).sum()>5 else -W12[t],3),'EQ':lambda t:full(np.where(ok[t],1.,np.nan)),'IV':lambda t:full(iv[t])}
def sim(a):
    a=pd.DataFrame(a).rolling(4,min_periods=1).mean().values; W=np.zeros((len(C),n))
    for k,t in enumerate(w.DEC): W[t+2:(w.DEC[k+1]+2 if k+1<len(w.DEC) else None)]=a[k]
    return (W*r).sum(1)+(1-W.sum(1))*w.RF-np.abs(np.diff(W,axis=0,prepend=np.zeros((1,n)))).sum(1)*COST,W
OUT={}
for k,f in RULES.items(): a=[f(t) for t in w.DEC]; OUT[k]=sim(a); OUT[k+'T']=sim([v*up[t] for v,t in zip(a,w.DEC)])
S=w.STAGES; lock=[]
for s in (2,3): v=max(OUT,key=lambda k:nw(w.diff(OUT[k][0],S[1][0],S[s-1][1]),8)); d=w.diff(OUT[v][0],*S[s]); lock.append(d); print(f'stage {s}: locked {v} CAGR/DD %.1f/%.0f S&P %.1f/%.0f difference %.1f t %.2f'%(*w.perf(OUT[v][0],*S[s]),*w.perf(w.SPX,*S[s]),5200*d.mean(),nw(d,8)))
d=np.concatenate(lock); print('VERDICT %.1f%%/yr t %.2f'%(5200*d.mean(),nw(d,8))); A,B='1998-01-01','2026-12-31'; rows={}
for k,x in {**{k:v[0] for k,v in OUT.items()},'S&P held':w.SPX}.items(): z=w.diff(x,A,B); rows[k]=[*['%.1f/%.0f'%w.perf(x,*S[s]) for s in S],*np.round(w.perf(x,A,B),1),round(5200*z.mean(),1),round(nw(z,8),2) if k!='S&P held' else 0,round(w.taxed(x,A,B,k not in('EQ','S&P held')),1)]
print(pd.DataFrame(rows,index=['1998-2006','2007-2016','2017-2026','CAGR','DD','minus S&P','t','after tax']).T.sort_values('CAGR',ascending=False).to_string())
e=R.EIS.fillna(0).values; usd=pd.Series(w.SPX,w.DATES); ils=((1+usd)*(1+fx.pct_change().fillna(0))-1).values; eils=((1+R.EIS.fillna(0))*(1+fx.pct_change().fillna(0))-1).values
for a,b in (('2008-04-01','2016-12-31'),('2017-01-01',B),('2008-04-01',B)): print(a[:4],b[:4],'CAGR/DD: Israel $ %.1f/%.0f'%w.perf(e,a,b),'S&P $ %.1f/%.0f'%w.perf(w.SPX,a,b),'| in shekels Israel %.1f/%.0f'%w.perf(eils,a,b),'S&P %.1f/%.0f'%w.perf(ils,a,b),'| 80/20 S&P+Israel $ %.1f/%.0f'%w.perf(.8*w.SPX+.2*e,a,b))
i=list(C.columns).index('EIS'); W=OUT['WAx5'][1]; print('weeks with Israel in top 5: %.0f%%'%(100*(W[w.DATES>='2009-04-01'][:,i]>0).mean())); held=W[-1]; print('WAx5 now',{c:round(x,2) for c,x in zip(C.columns,held) if x>0}); print('W12 big index now',dict(zip(w.N,w.OUT['W12'][1][-1].round(2))))
h={c:w.perf(R[c].fillna(0).values,'2013-06-01',B)[0] for c in C.columns if C[c].notna()[pd.Timestamp('2013-06-03')]}; h=pd.Series(h).sort_values(ascending=False).round(1); print('held since mid-2013:',h.head(5).to_dict(),'EIS rank',list(h.index).index('EIS')+1,'of',len(h),h['EIS'])
