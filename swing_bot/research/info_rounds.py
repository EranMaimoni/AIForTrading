"""Second protocol: 18 months to build, 6 months to test, slide by 6 months.
  python info_rounds.py fit            fits every contestant (prints nothing about results)
  python info_rounds.py show 1 [2 3]   results of the given stages only"""
import sys,time,warnings
import numpy as np,pandas as pd,lightgbm as lgb
import rounds as R
from rounds import cohorts,buffered,nw,cs_rank,linear,top,ic,PICKS,KEEP
from engine2 import books
warnings.filterwarnings('ignore')
STAGES={1:('2019-07-01','2021-12-31'),2:('2022-01-01','2023-12-31'),3:('2024-01-01','2026-12-31')}
HALVES=[pd.Timestamp(y,m,1) for y in range(2019,2027) for m in (1,7)][1:]
GBM=dict(n_estimators=150,learning_rate=0.03,num_leaves=15,min_child_samples=2000,subsample=0.5,subsample_freq=1,colsample_bytree=0.5,reg_lambda=10,n_jobs=4,verbose=-1,random_state=0)
class Info:
    hold=4
    def __init__(s,path='../data/info.npz'):
        z=np.load(path,allow_pickle=True)
        for k in ('w','i','X','y','has_y','cost','rows','spy'): setattr(s,k,z[k])
        s.first,s.week=np.clip(z['first'],-1,3),np.clip(z['week'],-1,3); s.dates=pd.DatetimeIndex(z['dates']); s.names=list(z['names']); s.K=22; s.W,s.N=s.first.shape; s.start=np.searchsorted(s.w,np.arange(s.W+1)); s.week_date=s.dates[s.rows]; s.year=s.week_date.year.values
    def build(s,test): 
        first=np.searchsorted(s.dates,test); return np.flatnonzero((s.week_date>=test-pd.DateOffset(months=18))&(s.rows+20<first))
    def mask(s,weeks): m=np.zeros(s.W,bool); m[weeks]=True; return m[s.w]
def moments(D):
    ok=D.has_y; K=D.X.shape[1]; XX,Xy,n=np.zeros((D.W,K,K)),np.zeros((D.W,K)),np.zeros(D.W)
    for w in range(D.W):
        r=slice(D.start[w],D.start[w+1]); x,y=D.X[r][ok[r]].astype(float),D.y[r][ok[r]].astype(float); XX[w],Xy[w],n[w]=x.T@x,x.T@y,len(x)
    return XX,Xy,n
def weighted(XX,Xy,n,om,use):
    s=(om*n).sum(); q=dict(XX=np.tensordot(om,XX,1)[None],Xy=(om@Xy)[None],n=np.array([s])); return linear(q['XX'],q['Xy'],q['n'],np.array([0]),use,True)
def fit(D,new=9):
    """S average, L linear on the 18 build months, W relearned weekly, N non-linear, P with the 13 price signals.
    After stage 1: E linear on everything known so far, f the report counts only in the four weeks after it."""
    XX,Xy,n=moments(D); base=list(range(new)); fresh=[D.names.index(k+'4') if k+'4' in D.names else D.names.index(k) for k in D.names[:new]]; price=list(range(new,new+13)); sets={'':base,'P':base+price,'f':fresh}; P={m+p:np.full(len(D.w),np.nan,np.float32) for p in sets for m in 'SLWE'}; P['N']=np.full(len(D.w),np.nan,np.float32); B={}
    for t in HALVES:
        te=(D.week_date[D.w]>=t)&(D.week_date[D.w]<t+pd.DateOffset(months=6)); b=D.build(t); past=np.flatnonzero((D.week_date>='2018-01-01')&(D.rows+20<np.searchsorted(D.dates,t)))
        for p,use in sets.items():
            P['S'+p][te]=D.X[te][:,use].sum(1)
            for m,k in (('L',b),('E',past)): c=linear(XX,Xy,n,k,np.array(use),True); P[m+p][te]=D.X[te]@c; B[m+p,t.date()]=c
        tr=D.mask(b)&D.has_y; P['N'][te]=lgb.LGBMRegressor(**GBM).fit(D.X[tr][:,:new],D.y[tr]).predict(D.X[te][:,:new])
    age=np.arange(D.W)
    for w in range(D.W):
        if D.week_date[w]<HALVES[0] or D.start[w]==D.start[w+1]: continue
        k=np.flatnonzero((D.rows+20<=D.rows[w])&(n>100)); om=np.zeros(D.W); om[k]=0.5**((w-age[k])/52)
        for p,use in sets.items(): c=weighted(XX,Xy,n,om,np.array(use)); P['W'+p][D.start[w]:D.start[w+1]]=D.X[D.start[w]:D.start[w+1]]@c; B['W'+p,D.week_date[w].date()]=c
    P['C']=np.random.default_rng(2).random(len(D.w)).astype(np.float32); np.savez('../data/info_pred.npz',**P); pd.DataFrame({f'{a}|{b}':c for (a,b),c in B.items()},index=D.names).to_csv('../data/info_weights.csv')
class Bot:
    def __init__(s,D,path='../data/panel_info.npz'):
        p=np.load(path,allow_pickle=True); s.D=D; s.V,s.O,s.H,s.L,s.C=(p[k] for k in ('valid','o','h','l','c')); s.hair=p['hair'].astype(float); s.A=np.load('../data/info.npz',allow_pickle=True)['atr']; s.dec=np.zeros(len(D.dates),bool); s.dec[D.rows]=True
    def run(s,p,a,b,k=PICKS,n=1,best=True,sm=5.,tm=10.,tr=5.,maxd=60,slots=15):
        """p = score of every table row (None: a random choice from the whole universe)"""
        D=s.D; t0,t1=np.searchsorted(D.dates,pd.Timestamp(a)),np.searchsorted(D.dates,pd.Timestamp(b),side='right'); T=t1-t0; q=slice(t0,t1); S,c=np.full((T,D.N),np.nan),np.full((T,D.N),.0025,np.float32)
        for w in np.flatnonzero((D.rows>=t0)&(D.rows<t1)):
            r=np.arange(D.start[w],D.start[w+1]) if p is None else top(D,p,w,k); S[D.rows[w]-t0,D.i[r]]=1. if p is None else p[r]; c[D.rows[w]-t0,D.i[r]]=D.cost[r]
        return books(s.O[q],s.H[q],s.L[q],np.nan_to_num(s.C[q]),s.A[q],s.V[q],np.zeros((T,D.N),bool),s.hair,c,S,s.dec[q].copy(),0,T,slots,sm,tm,tr,maxd,0.,1.,slots,np.zeros(T),1.,1e4,0 if best and p is not None else 1,np.arange(n),4000)[0]
def show(D,stages,models,suffix=('','+')):
    P=dict(np.load('../data/info_pred.npz')); base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False); E,I={},{}
    for m in models:
        p=P[m]; I[m]=ic(D,p)
        for x in suffix: E[m+x]=(buffered(D,p)[0] if x else cohorts(D,lambda w:top(D,p,w) if np.isfinite(p[D.start[w]:D.start[w+1]]).any() else None,True))-base
    E,I=pd.DataFrame(E,index=D.week_date),pd.DataFrame(I,index=D.week_date); bot=Bot(D); spy=pd.Series(D.spy,D.dates); rows=[]; a0,b0=STAGES[min(stages)][0],STAGES[max(stages)][1]
    H=[(f'{y}-{h}-01',f'{y}-{e}') for y in range(2019,2027) for h,e in (('01','06-30'),('07','12-31'))]; H=[h for h in H if a0<=h[0]<=b0]; B={m:[100*(bot.run(P[m],*h)[0,-1]/1e4-1) for h in H] for m in models}; B['random']=[100*(bot.run(None,*h,n=200)[:,-1].mean()/1e4-1) for h in H]; B['SPY']=[100*(spy[h[0]:h[1]].iloc[-1]/spy[:h[0]].iloc[-1]-1) for h in H]; B=pd.DataFrame(B,index=[h[0] for h in H])
    for a,b,tag in [(*STAGES[s],f'stage {s}') for s in stages]+([(a0,b0,'together')] if len(stages)>1 else []):
        q=(E.index>=a)&(E.index<=b); t=pd.DataFrame({'excess %/yr':5200*E[q].mean(),'t':E[q].apply(nw)}); t['IC']=[I[q][v.rstrip('+')].mean() for v in t.index]; t['t(IC)']=[nw(I[q][v.rstrip('+')]) for v in t.index]; g=B.loc[a:b]
        for v in t.index:
            if not v.endswith('+'): m=v; t.loc[v,'bot %/yr']=2*g[m].mean(); t.loc[v,'bot-random']=2*(g[m]-g['random']).mean(); t.loc[v,'bot-SPY']=2*(g[m]-g['SPY']).mean(); t.loc[v,'halves > random']=(g[m]>g['random']).sum()
        print(f"\n{tag}: {a} to {b}   {len(g)} half-years, random books {2*g['random'].mean():.1f} %/yr, SPY {2*g['SPY'].mean():.1f}\n"+t.round({'excess %/yr':1,'t':2,'IC':4,'t(IC)':1,'bot %/yr':1,'bot-random':1,'bot-SPY':1}).sort_values('t',ascending=False).to_string())
    return E,I,B
if __name__=='__main__':
    t=time.time(); D=Info()
    if sys.argv[1]=='fit': fit(D)
    else: show(D,[int(x) for x in sys.argv[3:]],sys.argv[2].split(','))
    print('secs',round(time.time()-t))
