"""Attempts to break protocol 20 (exploratory): is the simulator honest, and is the long sleeve luck?"""
import sys,pickle,numpy as np,pandas as pd,trader_rounds as R
from trader_rounds import T,stat,against,A0,B0,d,P
from concurrent.futures import ProcessPoolExecutor
import dataclasses
SYM=P['syms']; ALL=('2019-07-01','2026-12-28'); L={'long':'L1'}
def job(a):
    kind,v=a
    if not hasattr(R,'X'): R.X=pickle.load(open('../data/trader_x.pkl','rb')); R.BR=R.Bars(); R.SP=pickle.load(open('../data/trader_spy.pkl','rb'))
    X=R.X; spec=dict(T.SLEEVES['long']); old=T.SLEEVES['long']; pool=T.POOL; keep=T.KEEP; ch=T.choose; span=ALL
    if kind=='empty': ch=lambda n,x,c:pd.Series(dtype=float)
    if kind=='slots': spec['rules']=dataclasses.replace(spec['rules'],slots=v)
    if kind=='exit': spec['rules']=dataclasses.replace(spec['rules'],**v)
    if kind=='keep': T.KEEP=v
    if kind=='late':                     # the same scores, known v sessions later
        X={t:(x,None) for t,(x,c) in X.items()}
        for t,(x,c) in R.X.items():
            if c is not None and t+v in X: X[t+v]=(X[t+v][0],c)
    if kind=='start': span=(v,ALL[1])
    if kind=='skip':                     # the v-th best and on, not the very best
        ch=lambda n,x,c:pd.concat([(s:=T.choose(n,x,c)).iloc[v:],s.iloc[:v]-9])
    if kind=='S3': e,tr=R.simulate(X,R.BR,R.SP,{'short':'S3'},*A0,only='short'); return a,e,tr
    T.SLEEVES['long']=spec; e,tr=R.simulate(X,R.BR,R.SP,L,*span,choice=ch,only='long'); T.SLEEVES['long']=old; T.POOL,T.KEEP=pool,keep; return a,e,tr
J=[('empty',0),('base',0),('S3',0),*[('slots',k) for k in(5,10,15,25)],('exit',{'stop_atr':0,'trail_atr':0}),('exit',{'target_atr':10}),('keep',100),('keep',400),*[('late',k) for k in(1,2,3,4)],*[('skip',k) for k in(7,14,21)],*[('start',x) for x in('2019-08-01','2019-10-01','2020-01-02')]]
with ProcessPoolExecutor(4) as p: O=list(p.map(job,J))
def show(e,span):
    m=(e.index>=span[0])&(e.index<=span[1]); z=e['long'].values/5e3; i=np.flatnonzero(m); z=z[i]/(z[i[0]-1] if i[0] else 1); s=R.spyline((str(e.index[i[0]].date()),span[1])); return '%.1f/%.0f vs SPY %+.1f t %.2f'%(*stat(z),*against(z,s))
for a,e,tr in O:
    if a[0]=='S3':
        q=pd.DataFrame(tr); q['s']=[SYM[k] for k in q.symbol]; print('S3 worst',q.nsmallest(8,'return_pct')[['s','entry','exit','entry_price','exit_price','reason','return_pct']].to_string(index=False)); print('S3 median %.2f, reasons'%q.return_pct.median(),q.reason.value_counts().to_dict()); continue
    print(f'{a[0]:6}{str(a[1]):34} all {show(e,ALL):34} | 2019-22 {show(e,A0):34} | 2023-26 {show(e,B0)} | trades',len(tr))
q=pd.DataFrame(O[1][2]); q['s']=[SYM[k] for k in q.symbol]; q=q[q.exit>='2023']; print(q.nlargest(12,'pnl')[['s','entry','exit','entry_price','exit_price','reason','return_pct','pnl']].to_string(index=False)); print('2023-26: profit %.0f, of it the 5 best %.0f, the 10 best %.0f; without the best 10 the mean trade is %.2f%% (all %.2f%%)'%(q.pnl.sum(),q.pnl.nlargest(5).sum(),q.pnl.nlargest(10).sum(),q.drop(q.pnl.nlargest(10).index).return_pct.mean(),q.return_pct.mean()))
