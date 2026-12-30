"""Protocol 17: seven mechanical members vote on 1000 stocks a month. Do fixed or learned weights beat equal ones?"""
import numpy as np,pandas as pd,slow_rounds as s
from slow_data import rank,mean
from rounds import nw
ROLES=['accountant','valuer','industry','skeptic','expectations','technical','social']; H=63; ETA=2.; JUDGED=np.array([1.5,1.5,1,1,1.5,.75,.5]); LOCK='2022-01-01'; END='2026-12-31'
clamp=lambda L:np.clip(np.exp(ETA*(L-L.max(-1,keepdims=True)))/np.exp(ETA*(L-L.max(-1,keepdims=True))).mean(-1,keepdims=True),.5,2)
def outcomes():
    """did the stock beat SPY over the 63 sessions after the trade; a dead stock is sold at its last price less the haircut and the money waits"""
    D=s.D; T=len(s.d); L=np.cumsum(np.log1p(np.clip(s.RET,-.999,None)),0); m=np.cumsum(np.log1p(s.SPY)); y=np.full(len(D.i),np.nan); ex=y.copy()
    for w in s.mo:
        a=D.rows[w]+1; b=a+H
        if b>=T: continue
        r=np.arange(D.start[w],D.start[w+1]); i=D.i[r]; g=np.exp(L[b,i]-L[a,i]); dead=(s.LAST[i]<b)&(s.LAST[i]<T-6); g=np.where(dead,g*(1-s.hair[i]),g); e=g-np.exp(m[b]-m[a]); y[r]=e>0; ex[r]=e
    return y,ex
def members():
    z=np.load('../data/info.npz',allow_pickle=True); n=list(z['names']); att=z['X'][:,n.index('attention')]; A=np.load('../data/analyst.npz'); Z=s.Z; S=np.full((len(s.D.i),7),np.nan)
    for w in s.mo:
        r=np.arange(s.D.start[w],s.D.start[w+1]); S[r]=np.column_stack([rank(x) for x in(Z['discipline'][r],A['vp'][r],mean(rank(Z['quality'][r]),rank(Z['growth'][r])),A['safe'][r],A['expect'][r],Z['T'][r],SIGN*att[r])])
    return S
def chances(S,y):
    """walk-forward: the past hit rate of the same tenth of the member's own score"""
    P=np.full(S.shape,np.nan); hit=np.zeros((7,10)); num=hit.copy(); todo=[]; done=0; votes=[]
    for w in s.mo:
        r=np.arange(s.D.start[w],s.D.start[w+1]); t=s.D.rows[w]
        while todo and s.D.rows[todo[0]]+1+H<=t:
            q=todo.pop(0); u=np.arange(s.D.start[q],s.D.start[q+1]); done+=1
            for j in range(7):
                k=np.isfinite(S[u,j])&np.isfinite(y[u]); b=np.clip(((S[u,j][k]+.5)*10).astype(int),0,9); hit[j]+=np.bincount(b,y[u][k],10); num[j]+=np.bincount(b,minlength=10)
        todo.append(w)
        if done<6: continue
        base=hit.sum()/num.sum(); p=(hit+2000*base)/(num+2000)
        for j in range(7): k=np.isfinite(S[r,j]); P[r[k],j]=p[j,np.clip(((S[r[k],j]+.5)*10).astype(int),0,9)]
        P[r]=np.where(np.isfinite(P[r]),P[r],np.nanmean(P[r],1,keepdims=True)); votes.append(w)
    return P,votes
def main():
    D=s.D; y,ex=outcomes(); S=members(); P,vw=chances(S,y); M=len(vw); day=pd.DatetimeIndex([D.week_date[w] for w in vw]); known=np.array([sum(D.rows[q]+1+H<=D.rows[w] for q in vw) for w in vw]); lock=int((day<LOCK).sum()); R=[np.arange(D.start[w],D.start[w+1]) for w in vw]; ok=[r[np.isfinite(P[r]).all(1)&np.isfinite(y[r])] for r in R]
    loss=np.array([((P[r]-y[r][:,None])**2).mean(0) if len(r) else np.full(7,np.nan) for r in ok]); edge=np.nan_to_num(loss.mean(1,keepdims=True)-loss); N=np.array([len(r) for r in ok]); full=np.vstack([np.zeros(7),np.cumsum(edge*N[:,None]/10,0)]); W={'equal':np.ones((M,7)),'judged':np.tile(JUDGED/JUDGED.mean(),(M,1)),'fixed':np.tile(clamp(full[known[lock]]),(M,1)),'all':np.array([clamp(full[k]) for k in known])}
    rng=np.random.default_rng(17); reps=300; e=np.zeros((reps,M,7))
    for m,r in enumerate(ok):
        if len(r): x=r[rng.integers(0,len(r),(reps,4))]; l=(P[x]-y[x][...,None])**2; e[:,m]=(l.mean(2,keepdims=True)-l).sum(1)
    cum=np.concatenate([np.zeros((reps,1,7)),np.cumsum(e,1)],1); live=clamp(cum[:,known]); print('months',M,'locked from',day[lock].date(),'to',day[-1].date(),'| base hit rate',round(np.nanmean(y[np.concatenate(ok)]),3)); print(pd.DataFrame(dict(role=ROLES,brier_gain_build=1e4*edge[:known[lock]].mean(0),brier_gain_locked=1e4*edge[lock:known[-1]].mean(0),fixed=W['fixed'][0],all_last=W['all'][-1],live_last_median=np.median(live[:,-1],0),live_p10=np.quantile(live[:,-1],.1,0),live_p90=np.quantile(live[:,-1],.9,0))).round(2).to_string(index=False))
    Q=np.array([(P[r]-y[r][:,None]).T@(P[r]-y[r][:,None])/max(len(r),1) for r in ok]); br=lambda w:np.einsum('...mi,mij,...mj->...m',w,Q,w)/w.sum(-1)**2; use=np.arange(lock,M)[N[lock:]>0]; b0=br(W['equal'])[use]; out={}
    top=lambda j,r:np.where(S[r,j]>1/6,1,np.where(S[r,j]<-1/6,-1,0))
    def rest(w):
        p=np.full(len(D.i),np.nan); gain=[]
        for m,r in enumerate(R):
            p[r]=P[r]@w[m]/w[m].sum()
            if m>=lock and N[m]: v=np.column_stack([top(j,r) for j in range(7)]); buy=((v==1)@w[m]>w[m].sum()/2)&np.isfinite(ex[r]); gain.append((ex[r][buy].mean()-np.nanmean(ex[r]) if buy.any() else np.nan,buy.sum()))
        return s.sim(p,np.array(vw))[0],np.array(gain)
    sims={k:rest(w) for k,w in W.items()}; many=[rest(live[k]) for k in range(6)]; sims['live']=(np.mean([x[0] for x in many],0),np.mean([x[1] for x in many],0)); eq=sims['equal'][0]
    for k in('equal','judged','fixed','all','live'):
        b=(br(live)[:,use].mean(0) if k=='live' else br(W[k])[use]); g=b0-b; x,gain=sims[k]; f=s.diff(x,eq,LOCK,END); h=s.diff(x,s.SPY,LOCK,END); out[k]=['%.4f'%b.mean(),'%.2f'%(1e4*g.mean()),'%.2f'%nw(g) if k!='equal' else '','%.1f/%.0f'%s.perf(x,LOCK,END),'%.1f'%(5200*f.mean()),'%.2f'%nw(f) if k!='equal' else '','%.1f'%(5200*h.mean()),'%.2f'%nw(h),'%.2f%%'%(100*np.nanmean(gain[:,0])),'%.0f'%gain[:,1].mean()]
    print(pd.DataFrame(out,index=['Brier','better than equal x1e4','t','a year/worst','-equal','t','-SPY','t','bought: excess 3m','bought a month']).T.to_string()); print('SPY %.1f/%.0f | average stock %.1f/%.0f'%(*s.perf(s.SPY,LOCK,END),*s.perf(s.base(),LOCK,END))); lb=br(live)[:,use].mean(1); print('live: better than equal in %.0f%% of 300 repeats, mean gain x1e4 %.2f'%(100*(lb<b0.mean()).mean(),1e4*(b0.mean()-lb.mean())))
SIGN=-1   # much attention is a bad sign
if __name__=='__main__': main()
