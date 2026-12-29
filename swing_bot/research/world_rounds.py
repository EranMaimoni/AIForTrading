"""Fourth protocol: five large equity indexes, one at a time or as a changing mix."""
import itertools
import numpy as np,pandas as pd
from dec import decision_mask
from rounds import nw
P=pd.read_pickle('../data/world.pkl').loc['1994-05-04':].ffill(); R=P.pct_change(fill_method=None).fillna(0); RF=(P['^IRX'].shift(1)/100/252).fillna(0).values; DATES=P.index
ndx=R['^NDX'].where(DATES<='1999-03-10',R.QQQ); old=.5*R.VFINX+.25*R.VEURX+.15*R.VPACX+.10*R.VEIEX; world=old.where(DATES<='2008-03-28',R.ACWI)
N=['S&P','Nasdaq','World','Europe','Emerging']; r=pd.DataFrame({'S&P':R.VFINX,'Nasdaq':ndx,'World':world,'Europe':R.VEURX,'Emerging':R.VEIEX}); c=(1+r).cumprod(); SPX=r['S&P'].values
DEC=np.flatnonzero(decision_mask(DATES)); DEC=DEC[DEC>=760]; COST=.0005; STAGES={1:('1998-01-01','2006-12-31'),2:('2007-01-01','2016-12-31'),3:('2017-01-01','2026-12-31')}
m=lambda a,b=0:c.shift(b)/c.shift(a)-1; rk=lambda x:x.rank(axis=1); WA=rk(m(21))+rk(m(63))+rk(m(126))+rk(m(252)); vol=r.rolling(126).std(); up=(c>c.rolling(200).mean()).values
GRID=np.array([g for g in itertools.product(range(5),repeat=5) if sum(g)==4])/4; TILT=np.array([.4,.3,.2,.1,0])
def one(x): w=np.zeros(5); w[np.argmax(x)]=1; return w
def tilt(x): w=np.zeros(5); w[np.argsort(-x,kind='stable')]=TILT; return w
def sharpe(t): x=r.values[t-755:t+1]; e=GRID@(x.mean(0)-RF[t-755:t+1].mean()); return GRID[np.argmax(e/np.sqrt(np.einsum('ij,jk,ik->i',GRID,np.cov(x.T),GRID)))]
RULES={'W12':lambda t:one(m(252).values[t]),'W6':lambda t:one(m(126).values[t]),'WA':lambda t:one(WA.values[t]),'C1':lambda t:one(-m(252).values[t]),'C3':lambda t:one(-m(756).values[t] if t>=756 else -m(252).values[t]),'EQ':lambda t:np.full(5,.2),'MR':lambda t:tilt(WA.values[t]),'MC':lambda t:tilt(-m(756).values[t]),'IV':lambda t:(1/vol.values[t])/(1/vol.values[t]).sum(),'SH':sharpe}
def sim(a):
    w=pd.DataFrame(a).rolling(4,min_periods=1).mean().values; W=np.zeros((len(r),5))
    for k,t in enumerate(DEC): W[t+2:(DEC[k+1]+2 if k+1<len(DEC) else None)]=w[k]     # decided at close t, bought at close t+1, earns from t+2
    ch=np.abs(np.diff(W,axis=0,prepend=np.zeros((1,5)))).sum(1); return (W*r.values).sum(1)+(1-W.sum(1))*RF-ch*COST,W,ch
OUT={}
for k,f in RULES.items(): a=[f(t) for t in DEC]; OUT[k]=sim(a); OUT[k+'T']=sim([w*up[t] for w,t in zip(a,DEC)])
def diff(x,a,b): q=(DATES>=a)&(DATES<=b); g=np.arange(q.sum())//5; return pd.Series(np.log1p(x[q])-np.log1p(SPX[q])).groupby(g).sum().values
def perf(x,a,b): x=x[(DATES>=a)&(DATES<=b)]; e=np.cumprod(1+x); return 100*(e[-1]**(252/len(x))-1),100*(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()
def taxed(x,a,b,yearly,rate=.25):
    s=pd.Series(x,DATES).loc[a:b]; y=(1+s).groupby(s.index.year).prod()-1; v,carry=1.,0.
    if not yearly: g=(1+y).prod(); v=g-rate*max(0,g-1)
    else:
        for q in y: gain=v*q+carry; tax=rate*max(0,gain); carry=min(0,gain); v=v*(1+q)-tax
    return 100*(v**(252/len(s))-1)
if __name__=='__main__':
    ref={'S&P 500 held':SPX}|{n+' held':r[n].values for n in N[1:]}|{'50/50 S&P+Nasdaq (hindsight)':(r['S&P']+r.Nasdaq).values/2}; lock=[]
    for s in (2,3): v=max(OUT,key=lambda k:nw(diff(OUT[k][0],STAGES[1][0],STAGES[s-1][1]),8)); d=diff(OUT[v][0],*STAGES[s]); lock.append(d); print(f'stage {s}: locked {v}  CAGR/DD %.1f/%.0f  S&P %.1f/%.0f  difference %.1f%%/yr t %.2f'%(*perf(OUT[v][0],*STAGES[s]),*perf(SPX,*STAGES[s]),5200*d.mean(),nw(d,8)))
    d=np.concatenate(lock); print('VERDICT locked, stages 2-3: %.1f%%/yr t %.2f'%(5200*d.mean(),nw(d,8))); rows={}
    A,B='1998-01-01','2026-12-31'
    for k,x in {**{k:v[0] for k,v in OUT.items()},**ref}.items(): z=diff(x,A,B); rows[k]=[*[f'{perf(x,*STAGES[s])[0]:.1f}/{perf(x,*STAGES[s])[1]:.0f}' for s in STAGES],*np.round(perf(x,A,B),1),round(5200*z.mean(),1),round(nw(z,8),2) if k[:3]!='S&P' else 0,round(taxed(x,A,B,k in OUT and k not in('EQ',)),1)]
    print(pd.DataFrame(rows,index=['1998-2006','2007-2016','2017-2026','all CAGR','all DD','minus S&P','t','after tax']).T.sort_values('all CAGR',ascending=False).to_string())
    print('yearly turnover %',{k:round(100*v[2][760:].sum()/2/29) for k,v in OUT.items() if k in('W12','WA','MR','SH','C3')})
