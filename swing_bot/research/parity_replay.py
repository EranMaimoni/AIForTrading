"""trades of the real bot (replayed week by week) against the research engine, same weeks"""
import sys; sys.argv=['x']
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from rounds_first import *
syms=np.load('../data/panel95.npz',allow_pickle=True)['syms']; p=P['RU_without_season']
def sim(score,a='2026-09-08',b='2026-12-28',slots=15):
    t0,t1=np.searchsorted(D.dates,pd.Timestamp(a)),np.searchsorted(D.dates,pd.Timestamp(b),side='right'); T=t1-t0; s=np.full((T,D.N),np.nan); c=np.full((T,D.N),.0025,np.float32)
    for w in np.flatnonzero((D.rows>=t0)&(D.rows<t1)): r=np.arange(D.start[w],D.start[w+1]); s[D.rows[w]-t0,D.i[r]]=score[r]; c[D.rows[w]-t0,D.i[r]]=D.cost[r]
    q=slice(t0,t1); E,X,ti,te,tx,tr,tw,n=books(bot.O[q],bot.H[q],bot.L[q],np.nan_to_num(bot.C[q]),bot.A[q],bot.V[q],np.zeros((T,D.N),bool),np.zeros(D.N),c,s,bot.dec[q].copy(),0,T,slots,5.,10.,5.,60,0.,1.,slots,np.zeros(T),1.,1e4,0,np.arange(1),4000)
    d=D.dates[q]; k=n[0]; return pd.DataFrame(dict(symbol=syms[ti[0][:k]],entry=d[te[0][:k]].strftime('%Y-%m-%d'),exit=d[tx[0][:k]].strftime('%Y-%m-%d'),ret=100*tr[0][:k],why=tw[0][:k])),pd.Series(E[0],d)
t,e=sim(p); live=pd.read_csv('../data/replay_state/trades.csv'); live=live[live.book=='dynamic']; eq=pd.read_csv('../data/replay_state/equity.csv',index_col='date')
closed=t[t.why!=6]; m=closed.merge(live,on=['symbol','entry','exit'],how='outer',indicator=True); print('closed trades: research',len(closed),'bot',len(live),'identical symbol+entry+exit',int((m._merge=='both').sum())); print(m[m._merge!='both'][['symbol','entry','exit','_merge']].to_string())
b=m[m._merge=='both']; print('max difference in trade result, %-points',round((b.ret-b.return_pct).abs().max(),3)); print('equity research',round(e.iloc[-1],2),'bot',eq.dynamic.iloc[-1],'max gap %',round(100*(e.reindex(pd.to_datetime(eq.index)).values/eq.dynamic.values-1).__abs__().max(),3)); print(eq.iloc[-1].to_dict())
