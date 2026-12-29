"""Weekly table for the second protocol: the 1000 most traded stocks that have a rank, delisted ones included, with 9 new signals and the 13 price signals.
Every table row is used only from the day after its date."""
import sys,time
import numpy as np
import pandas as pd
from dec import decision_mask
from feats import wilder, truerange
from rounds_data import signal_rows, ranks, SIGNALS as OLD, EXTRA
from rounds_more import more_rows
from rounds_neutral import loadings
FRESH=['surprise4','reaction4']      # after stage 1: the report counts only in the four weeks after it
NEW=['rank','rev4','rev12','recent','sales12','surprise','reaction','soon','cheapvol']
PRICE=OLD+['day_mom','day_rev']; TOP=1000
class Snap:
    """newest snapshot dated before each decision, at most 9 days old"""
    def __init__(s,table,rows,dates): s.g={d:h for d,h in table.groupby('date',sort=True)}; s.days=np.array(sorted(s.g)); s.at=[]; 
    def day(s,t):
        k=np.searchsorted(s.days,np.datetime64(t))-1; return None if k<0 or (np.datetime64(t)-s.days[k])/np.timedelta64(1,'D')>9 else s.days[k]
def main(path='../data/panel_info.npz',out='../data/info.npz'):
    t0=time.time(); z=np.load(path,allow_pickle=True); syms,dates=z['syms'],pd.DatetimeIndex(z['dates']); V,O,H,L,C,raw,dv=[z[k] for k in ('valid','o','h','l','c','raw','dv')]; C=np.where(V,C,np.nan).astype(np.float32); T,N=C.shape
    b=pd.read_pickle('../data/index.pkl')['SPY'].adj; spy=b.reindex(dates).values.astype(float); assert np.isfinite(spy).all()
    dec=np.flatnonzero(decision_mask(dates)); rows=dec[dec>=252]; W=len(rows)
    tr,_=truerange(H,L,C,V); tr[~np.isfinite(tr)]=0; atr=wilder(tr,V,14)
    S=signal_rows(C,H,dv,V,spy,rows,len(OLD)+len(EXTRA)); M=more_rows(O,C,V,spy,rows)[:2]; mdv=S[len(OLD)]; ff=pd.DataFrame(C).ffill().values; print('price signals',round(time.time()-t0),'s',flush=True)
    import json
    si={s:k for k,s in enumerate(syms)}; COL={s:[si[x] for x in v if x in si] for s,v in json.load(open('../data/columns.json')).items()}; seen=np.vstack([np.zeros((1,N),np.int32),np.cumsum(V,0,dtype=np.int32)])
    def col(t,s):
        """the panel column that this ticker meant on day t: of the columns that traded that day, the one with most bars in the last three months"""
        c=[k for k in COL.get(s,()) if V[t,k]]
        return -1 if not c else c[0] if len(c)==1 else max(c,key=lambda k:seen[t+1,k]-seen[max(0,t-62),k])
    def cols(t,names):
        o=np.empty(len(names),np.int64)
        for k,s in enumerate(names): o[k]=col(t,s)
        return o
    X={k:np.full((W,N),np.nan,np.float32) for k in NEW+FRESH}
    # ---- Zacks rank
    R=Snap(pd.read_parquet('../data/rank_all.parquet'),rows,dates)
    for w,t in enumerate(rows):
        d=R.day(dates[t])
        if d is None: continue
        h=R.g[pd.Timestamp(d)]; c=cols(t,h.act_symbol.values); ok=c>=0; X['rank'][w,c[ok]]=h.score.values[ok]
    print('rank',round(time.time()-t0),'s',flush=True)
    # ---- estimates: change for the same fiscal year, nothing for 14 weeks around a split
    sp=pd.read_csv('../data/all_splits.csv',keep_default_na=False,na_values=['']); sp['ex']=pd.to_datetime(sp.ex_date); SPL={s:h.ex.values for s,h in sp.groupby('sym')}
    def recently_split(s,a,b): return s in SPL and ((SPL[s]>=np.datetime64(a)-np.timedelta64(10,'D'))&(SPL[s]<=np.datetime64(b)+np.timedelta64(7,'D'))).any()
    E=pd.read_parquet('../data/eps_estimate.parquet'); Q=E[E.period=='Current Quarter'][['date','act_symbol','period_end_date']]; A=E[E.period!='Current Quarter']; EA=Snap(A,rows,dates)
    SA=Snap(pd.read_parquet('../data/sales_estimate.parquet').query("period!='Current Quarter'"),rows,dates)
    key=lambda h:h.set_index(['act_symbol','period_end_date']); K={}
    def table(sn,d,tag):
        if (tag,d) not in K: h=key(sn.g[pd.Timestamp(d)]); K[tag,d]=h[~h.index.duplicated()]
        return K[tag,d]
    for w,t in enumerate(rows):
        d=EA.day(dates[t]); price=raw[t]
        if d is not None:
            a=table(EA,d,'e'); 
            x=(a.recent-a.consensus).groupby(level=0).mean(); c=cols(t,x.index.values); ok=c>=0; X['recent'][w,c[ok]]=x.values[ok]/price[c[ok]]
            for lag,n in ((4,'rev4'),(12,'rev12')):
                e=EA.day(dates[t]-pd.Timedelta(weeks=lag))
                if e is None: continue
                q=a[['consensus']].join(table(EA,e,'e')[['consensus']],how='inner',rsuffix='_old'); x=(q.consensus-q.consensus_old).groupby(level=0).mean(); s=x.index.values; c=cols(t,s); ok=(c>=0)&~np.array([recently_split(i,e,d) for i in s]); X[n][w,c[ok]]=x.values[ok]/price[c[ok]]
        d=SA.day(dates[t]); e=SA.day(dates[t]-pd.Timedelta(weeks=12))
        if d is not None and e is not None:
            q=table(SA,d,'s')[['consensus']].join(table(SA,e,'s')[['consensus']],how='inner',rsuffix='_old'); q=q[(q.consensus_old>0)&(q.consensus>0)]; x=(q.consensus/q.consensus_old-1).groupby(level=0).mean(); c=cols(t,x.index.values); ok=c>=0; X['sales12'][w,c[ok]]=x.values[ok]
        for k in [k for k in K if (dates[t]-pd.Timestamp(k[1])).days>120]: del K[k]
    print('estimates',round(time.time()-t0),'s',flush=True)
    # ---- reports: Zacks moves "current quarter" forward once the company has reported
    Q=Q.sort_values(['act_symbol','date']); Q['prev_pe']=Q.groupby('act_symbol').period_end_date.shift(1); Q['prev_date']=Q.groupby('act_symbol').date.shift(1); gap=(Q.period_end_date-Q.prev_pe).dt.days; J=Q[(gap>=60)&(gap<=200)&((Q.date-Q.prev_date).dt.days<=21)]
    eh=pd.read_csv('../data/csv/eps_history.csv',keep_default_na=False,na_values=['']); eh['period_end_date']=pd.to_datetime(eh.period_end_date); eh=eh.dropna().set_index(['act_symbol','period_end_date']); eh=eh[~eh.index.duplicated()]; sur=(eh.reported-eh.estimate).to_dict()
    wd=dates[rows].values; ti=lambda d:np.searchsorted(dates.values,np.datetime64(d),side='right')-1; nrep=0
    for s,h in J.groupby('act_symbol'):
        for a,b,pe in zip(h.prev_date.values,h.date.values,h.prev_pe.values):
            ta,tb=ti(a),ti(b); w0=np.searchsorted(wd,b,side='right')          # first decision after the snapshot that shows the report
            if ta<0 or w0>=W: continue
            c=col(tb,s) if V[tb].any() else -1
            if c<0: continue
            nrep+=1; w1=min(W,w0+12); r=(ff[tb,c]/ff[ta,c]-1)-(spy[tb]/spy[ta]-1); X['reaction'][w0:w1,c]=r; w4=min(W,w0+4); X['reaction4'][w0:w1,c]=np.nan; X['reaction4'][w0:w4,c]=r; X['surprise4'][w0:w1,c]=np.nan; v=sur.get((s,pd.Timestamp(pe)))
            if v is not None: X['surprise'][w0:w1,c]=v/raw[rows[w0:w1],c]; X['surprise4'][w0:w4,c]=v/raw[rows[w0:w4],c]
            y0,y1=np.searchsorted(wd,b+np.timedelta64(47*7,'D')),np.searchsorted(wd,b+np.timedelta64(51*7+1,'D')); X['soon'][y0:y1,c]=1.0    # the same report a year later is 0-4 weeks away
            q0,q1=np.searchsorted(wd,b+np.timedelta64(8*7,'D')),np.searchsorted(wd,b+np.timedelta64(12*7+1,'D'))
            if b<np.datetime64('2018-12-31'): X['soon'][q0:q1,c]=1.0          # no last year in the table yet: a quarter after the last report
    X['soon'][np.isnan(X['soon'])&np.isfinite(X['rank'])]=0.0; print('reports found',nrep,round(time.time()-t0),'s',flush=True)
    # ---- options
    vh=pd.read_parquet('../data/vol_hist.parquet')[['date','act_symbol','hv_current','iv_current']].dropna(); vh=vh[(vh.hv_current>0)&(vh.iv_current>0)]; I=Snap(vh,rows,dates)
    for w,t in enumerate(rows):
        d=I.day(dates[t])
        if d is None: continue
        h=I.g[pd.Timestamp(d)]; c=cols(t,h.act_symbol.values); ok=c>=0; X['cheapvol'][w,c[ok]]=-np.log(h.iv_current.values/h.hv_current.values)[ok]
    # ---- universe, ranks, common noise, outcomes
    ok=np.isfinite(S[0])&(raw[rows]>=5)&np.isfinite(atr[rows])&np.isfinite(X['rank']); U=ok&(pd.DataFrame(np.where(ok,mdv,np.nan)).rank(axis=1,ascending=False).values<=TOP)
    w,i=np.nonzero(U); cut=lambda x:ranks(np.where(U,x,np.nan))[w,i]; A=np.column_stack([cut(X[k]) for k in NEW]+[cut(S[k]) for k in range(len(OLD))]+[cut(m) for m in M]+[cut(X[k]) for k in FRESH]).astype(np.float32); names=NEW+PRICE+FRESH; cover={k:round(float(np.isfinite(X[k][w,i]).mean()),3) for k in NEW}
    entry=np.full((W,N),np.nan,np.float32); fwd,first,week=entry.copy(),entry.copy(),entry.copy(); hair=1-z['hair']; lastbar=np.where(V.any(0),T-1-np.argmax(V[::-1],0),0)
    def value(t):   # a company that stopped trading in distress is worth less than its last price
        return ff[t]*np.where(lastbar<t-1,hair,1)
    for k,t in enumerate(rows):
        if t+1<T: entry[k]=np.where(V[t+1]&(O[t+1]>0),O[t+1],np.nan)
        if t+20<T: fwd[k]=value(t+20)/entry[k]-1
        if k+1<W: first[k]=value(rows[k+1])/entry[k]-1; week[k]=value(rows[k+1])/value(t)-1
    y=ranks(np.where(U,fwd,np.nan))[w,i]; has=np.isfinite(fwd[w,i]); start=np.searchsorted(w,np.arange(W+1)); Xn=np.zeros_like(A); yn=np.zeros(len(w),np.float32); a,b_=names.index('calm'),names.index('lowbeta')
    for k in range(W):
        r=np.arange(start[k],start[k+1])
        if len(r)<100: continue
        B=loadings(C,V,rows[k],i[r],A[r,a],A[r,b_]); q,_=np.linalg.qr(B); Xn[r]=A[r]-q@(q.T@A[r]); g=has[r]
        if g.sum()>100: qo,_=np.linalg.qr(B[g]); e=y[r][g]-qo@(qo.T@y[r][g]); yn[r[g]]=pd.Series(e).rank(pct=True).values-.5
    cost=np.where(mdv>=2e8,.0005,np.where(mdv>=5e7,.0010,np.where(mdv>=2e7,.0015,.0025)))[w,i].astype(np.float32)
    np.savez(out,w=w,i=i,X=Xn,Xraw=A,y=yn,has_y=has,cost=cost,mdv=mdv[w,i],first=first,week=week,rows=rows,dates=dates.values,spy=spy,names=np.array(names),atr=atr)
    n=pd.Series(U.sum(1),index=dates[rows]); dead=pd.Series((i>=int(z['current']))&(lastbar[i]<T-6),index=dates[rows][w]).groupby(lambda d:d.year).mean(); print('stocks per week',n.groupby(n.index.year).median().to_dict()); print('share later delisted',dead.round(3).to_dict()); print('coverage inside the universe',cover); print(round(time.time()-t0),'s')
if __name__=='__main__': main(*sys.argv[1:])
