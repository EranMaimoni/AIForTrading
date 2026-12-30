"""Protocol 19: follow members of Congress whose disclosed purchases beat SPY, drop those who weaken."""
import numpy as np,pandas as pd,slow_rounds as s
from rounds import nw
B=pd.read_pickle('../data/cong.pkl').sort_values('f').reset_index(drop=True); d=s.d; T=len(d); RET=s.RET; SP=s.SPY; LAST=s.LAST; HAIR=s.hair; L=np.cumsum(np.log1p(np.clip(RET,-.999,None)),0); M=np.cumsum(np.log1p(SP)); C=B.col.values; e0=d.searchsorted(B.f.values,side='right')+1   # the close of the second session after the filing
who=pd.factorize(B.filer_id)[0]; names=pd.factorize(B.filer_id)[1]; N=len(names)
def excess(H):
    x=np.full(len(B),np.nan)
    for k in range(len(B)):
        a=e0[k]; b=a+H
        if b>=T: continue
        c=C[k]; g=np.exp(L[b,c]-L[a,c])
        if LAST[c]<b and LAST[c]<T-6: q=max(LAST[c],a); g=np.exp(L[q,c]-L[a,c])*(1-HAIR[c])*np.exp(M[b]-M[q])
        x[k]=g-np.exp(M[b]-M[a])
    return x
me=[t for t in range(1,T-1) if d[t].month!=d[t+1].month]; me=[t for t in me if d[t]>=pd.Timestamp('2017-12-25')]
def scores(x,H,t):
    ok=(e0+H<=t)&(B.f.values>=np.datetime64(d[t]-pd.DateOffset(months=36)))&np.isfinite(x); n=np.bincount(who[ok],minlength=N); q=np.bincount(who[ok],x[ok],N)/(n+20); return np.where(n>=10,q,np.nan)
def run(H,mode='best'):
    x=excess(H); r=np.zeros(T); held=[]; w0=np.zeros(s.D.N+1); size=[]; first=None; used=[]; log=[]
    for j,t in enumerate(me):
        q=scores(x,H,t); live=(e0<=t+1)&(e0+H>t+1); act=set(who[live]); rk=pd.Series(q).rank(pct=True).values
        if mode=='best': held=[h for h in held if q[h]>0 and rk[h]>2/3]; held+=[h for h in np.argsort(-np.nan_to_num(q,nan=-9)) if q[h]>0 and h not in held][:10-len(held)]
        elif mode=='worst': held=[h for h in np.argsort(np.nan_to_num(q,nan=9)) if np.isfinite(q[h])][:10]
        else: held=sorted(act)
        w=np.zeros(s.D.N+1); part=1/max(10,len(held)) if mode!='all' else 1/max(1,len(held))
        for h in held:
            k=np.flatnonzero(live&(who==h)&(LAST[C]>t)); 
            if len(k): np.add.at(w,C[k],part/len(k))
        w[:-1]=np.minimum(w[:-1],.05); w[-1]=1-w[:-1].sum(); size.append(1-w[-1]); used.append(len(held)); log.append([names[h] for h in held]); a=t+2; b=(me[j+1]+2) if j+1<len(me) else T; v=w.copy(); fee=np.abs(w-w0)[:-1].sum()*.001+abs(w[-1]-w0[-1])*.0002
        for u in range(a,min(b,T)):
            g=np.append(RET[u],SP[u]); dead=np.flatnonzero((LAST==u-1)&(v[:-1]>0)) if u-1<T-6 else []
            for c in dead: v[-1]+=v[c]*(1-HAIR[c]); v[c]=0
            tot=v.sum(); lost=1-tot if u==a else 0; n=v*(1+g); r[u]=n.sum()/(1 if u==a else tot)-1-(fee if u==a else 0); v=n
        w0=v/v.sum()
    return r,x,np.array(size),np.array(used),log
A,Z=('2018-01-04','2020-12-31'),('2021-01-01','2026-12-31')
if __name__=='__main__':
    O={H:run(H) for H in(63,126,252)}; print('picks: average excess against SPY, no selection'); 
    for H,o in O.items(): x=o[1]; y=B.f.dt.year; print(f'  {H} days {100*np.nanmean(x):+.2f}% median {100*np.nanmedian(x):+.2f}% beat SPY {100*np.nanmean(x[np.isfinite(x)]>0):.0f}%',{int(k):round(100*v,1) for k,v in pd.Series(x).groupby(y).mean().items()})
    t=lambda r,p:nw(s.diff(r,s.SPY,*p)); g=lambda r,p:5200*s.diff(r,s.SPY,*p).mean()
    for H,(r,x,z,n,_) in O.items(): print(f'H {H}: build %.1f/%.0f, against SPY %+.1f t %.2f | locked %.1f/%.0f, against SPY %+.1f t %.2f | invested in picks %.0f%%, followed %.1f'%(*s.perf(r,*A),g(r,A),t(r,A),*s.perf(r,*Z),g(r,Z),t(r,Z),100*z.mean(),n.mean()))
    H=max(O,key=lambda h:t(O[h][0],A)); r=O[H][0]; print('SPY build %.1f/%.0f locked %.1f/%.0f'%(*s.perf(SP,*A),*s.perf(SP,*Z))); print('CHOSEN',H); yr=lambda r:{int(y):round(100*((1+pd.Series(r,d)[str(y)]).prod()-1)) for y in range(2018,2027)}; print('  by year',yr(r),'\n  SPY    ',yr(SP))
    for m in('all','worst'): q=run(H,m)[0]; print(m,'build %+.1f t %.2f | locked %.1f/%.0f, against SPY %+.1f t %.2f'%(g(q,A),t(q,A),*s.perf(q,*Z),g(q,Z),t(q,Z))); 
    q=run(H,'worst')[0]; e=s.diff(r,q,*Z); print('best minus worst, locked %+.1f a year t %.2f'%(5200*e.mean(),nw(e)))
    x=O[H][1]; c=[]; top=[]; low=[]
    for k in range(5,len(me),6):
        t0=me[k]; f=scores(x,H,t0); nx=(e0>t0)&(e0<=t0+126)&np.isfinite(x); n=np.bincount(who[nx],minlength=N); a=np.bincount(who[nx],x[nx],N)/np.maximum(n,1); ok=np.isfinite(f)&(n>=3)
        if ok.sum()<10: continue
        c.append((d[t0].date(),ok.sum(),pd.Series(f[ok]).corr(pd.Series(a[ok]),method='spearman'),a[ok][f[ok]>=np.quantile(f[ok],2/3)].mean(),a[ok][f[ok]<=np.quantile(f[ok],1/3)].mean()))
    K=pd.DataFrame(c,columns=['date','members','corr','best third next','worst third next']); print(K.round(2).to_string(index=False)); v=K['corr']; h=K['best third next']-K['worst third next']; print('persistence: correlation %+.2f t %.2f | best minus worst third %+.1f%% t %.2f'%(v.mean(),v.mean()/v.std()*len(v)**.5,100*h.mean(),h.mean()/h.std()*len(h)**.5)); print('followed now',O[H][4][-1])
