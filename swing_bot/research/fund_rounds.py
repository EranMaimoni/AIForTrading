"""Sixth protocol: about 215 actively managed funds, the best few by several rules, or a changing mix."""
import sys,numpy as np,pandas as pd
from dec import decision_mask
from yahoo import fetch
from rounds import nw
W=pd.read_pickle('../data/world.pkl'); P=pd.read_pickle('../data/funds_raw.pkl').drop(columns=['AIBAX','MERFX','USNQX','PTLC'],errors='ignore'); D=P.index; w=W.ffill()
ndx=w['^NDX'].pct_change().where(D<='1999-03-10',w.QQQ.pct_change()).fillna(0); SPX=w.VFINX.pct_change().fillna(0).values; RF=(w['^IRX'].shift(1)/100/252).fillna(0).values
raw=P.ffill(limit=5).pct_change(fill_method=None); peer=raw.median(axis=1); x=raw.sub(peer,axis=0); sig=1.4826*x.abs().rolling(252,min_periods=60).median().shift(1); bad=(x.abs()>.025)&(x.abs()>8*sig); clean=raw.mask(bad,peer,axis=0)
STAGES={1:('1998-01-01','2006-12-31'),2:('2007-01-01','2016-12-31'),3:('2017-01-01','2026-12-31')}; A,B='1998-01-01','2026-12-31'
dec=np.flatnonzero(decision_mask(D)); per=D[dec].to_period('M'); DEC=dec[np.r_[per[1:]!=per[:-1],True]]; DEC=DEC[DEC>=760]; up=w.VFINX>w.VFINX.rolling(200).mean(); n=P.shape[1]
def top(v,k): o=np.zeros(n); g=np.flatnonzero(np.isfinite(v)); g=g[np.argsort(-v[g],kind='stable')][:k]; o[g]=1/len(g); return o
def simulate(R):
    r=R.fillna(0).values; L=np.log1p(r).cumsum(0); have=R.notna().rolling(756).sum().values>=740; S=pd.Series(SPX-RF,D); X=pd.DataFrame(r-RF[:,None],D); q=756; mx,my=S.rolling(q).mean().values[:,None],X.rolling(q).mean().values; sx,sy=S.rolling(q).var(ddof=0).values[:,None],X.rolling(q).var(ddof=0).values; b=(X.mul(S,axis=0).rolling(q).mean().values-mx*my)/sx; T=(my-b*mx)/np.sqrt(np.maximum(sy-b*b*sx,1e-12)/q)
    f=lambda v,t:np.where(have[t],v,np.nan); m=lambda a,t:L[t]-L[t-a]
    def aw(t): v=f(T[t],t); o=top(v,20)>0; z=np.where(o,np.maximum(v,0),0); return z/z.sum() if z.sum()>0 else o/o.sum()
    rules={'W12x1':lambda t:top(f(m(252,t),t),1),'W12x5':lambda t:top(f(m(252,t),t),5),'W12x20':lambda t:top(f(m(252,t),t),20),'W36x5':lambda t:top(f(m(756,t),t),5),'A36x5':lambda t:top(f(T[t],t),5),'A36x20':lambda t:top(f(T[t],t),20),'AW':aw,'C36x5':lambda t:top(f(-m(756,t),t),5),'EQ':lambda t:have[t]/have[t].sum()}; out={}
    for k,g in rules.items():
        a=np.array([g(t) for t in DEC])
        for tag,c in (('',a),('T',a*up.values[DEC][:,None])):
            s=pd.DataFrame(c).rolling(3,min_periods=1).mean().values; H=np.zeros((len(D),n))
            for i,t in enumerate(DEC): H[t+2:(DEC[i+1]+2 if i+1<len(DEC) else None)]=s[i]
            out[k+tag]=((H*r).sum(1)+(1-H.sum(1))*RF-np.abs(np.diff(H,axis=0,prepend=np.zeros((1,n)))).sum(1)*.0005,H)
    return out,have
def diff(x,y,a,b): q=(D>=a)&(D<=b); g=np.arange(q.sum())//5; return pd.Series(np.log1p(x[q])-np.log1p(y[q])).groupby(g).sum().values
def perf(x,a,b): x=x[(D>=a)&(D<=b)]; e=np.cumprod(1+x); return 100*(e[-1]**(252/len(x))-1),100*(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()
def verdict(out,name):
    l,le=[],[]
    for s in (2,3): v=max(out,key=lambda k:nw(diff(out[k][0],SPX,STAGES[1][0],STAGES[s-1][1]),8)); d=diff(out[v][0],SPX,*STAGES[s]); e=diff(out[v][0],out['EQ'][0],*STAGES[s]); l.append(d); le.append(e); print(f'{name} stage {s}: locked {v} %.1f/%.0f S&P %.1f/%.0f EQ %.1f/%.0f | minus S&P %.1f t %.2f'%(*perf(out[v][0],*STAGES[s]),*perf(SPX,*STAGES[s]),*perf(out['EQ'][0],*STAGES[s]),5200*d.mean(),nw(d,8)))
    d,e=np.concatenate(l),np.concatenate(le); print(f'{name} VERDICT minus S&P %.1f t %.2f, minus EQ %.1f t %.2f'%(5200*d.mean(),nw(d,8),5200*e.mean(),nw(e,8)))
if __name__=='__main__':
    print('days replaced',int(bad.values.sum()),'down',int((bad&(x<0)).values.sum()),'in December',int(bad[D.month==12].values.sum())); out,have=simulate(clean); print('funds eligible',{y:int(have[D.year==y].any(0).sum()) for y in(1998,2007,2017,2026)}); verdict(out,'clean'); o2,_=simulate(raw); verdict(o2,'raw')
    small=fetch('NAESX','1990-01-01','2026-12-29')[1].adj.reindex(D).ffill().pct_change().fillna(0).values; F=np.column_stack([SPX-RF,ndx.values-SPX,small-SPX]); rows={}
    def alpha(z,a): q=np.flatnonzero((D>=a)&(D<=B)); g=np.arange(len(q))//5; G=lambda v:pd.DataFrame(v[q]).groupby(g).sum().values; Y=G((z-RF)[:,None])[:,0]; X=np.column_stack([np.ones(len(Y)),G(F)]); c=np.linalg.lstsq(X,Y,rcond=None)[0]; e=Y-X@c; return 5200*c[0],nw(c[0]+e,8)
    for k,z in {**{k:v[0] for k,v in out.items()},'S&P held':SPX,'Nasdaq held':ndx.values}.items(): d=diff(z,SPX,A,B); rows[k]=[*['%.1f/%.0f'%perf(z,*STAGES[s]) for s in STAGES],*np.round(perf(z,A,B),1),round(5200*d.mean(),1),round(nw(d,8),2) if k!='S&P held' else 0,*(np.round(alpha(z,'2007-01-01'),1) if 'held' not in k else (0,0)),round(perf(o2[k][0],A,B)[0],1) if k in o2 else '']
    print(pd.DataFrame(rows,index=['1998-2006','2007-2016','2017-2026','CAGR','DD','-S&P','t','alpha07+','t07','raw CAGR']).T.sort_values('CAGR',ascending=False).to_string())
    single=[perf(clean[c].fillna(0).values,'2007-01-01',B)[0] for c in P if have[np.searchsorted(D,pd.Timestamp('2007-01-03')),list(P).index(c)]]; print('funds held since 2007: %d, beat S&P %.0f%%, median %.1f vs S&P %.1f'%(len(single),100*(np.array(single)>perf(SPX,'2007-01-01',B)[0]).mean(),np.median(single),perf(SPX,'2007-01-01',B)[0]))
    for k in ('W12x5','AW'): h=out[k][1][-1]; print(k,'now',{c:round(float(v),2) for c,v in zip(P.columns,h) if v>.04},'turnover/yr %.0f%%'%(100*np.abs(np.diff(out[k][1][D>=A],axis=0)).sum()/2/29))
