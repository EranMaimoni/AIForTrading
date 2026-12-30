"""Protocol 11, descriptive: 2013 to mid 2019 with yearly statements; only stocks that still trade, which flatters the rule."""
import numpy as np,pandas as pd,turn_rounds as t
from rounds import nw
z=np.load('../data/rounds.npz',allow_pickle=True); d=t.ld; V=t.LV; C=np.where(V,t.L95,np.nan).astype(np.float64); syms=list(t.L['syms']); si={x:k for k,x in enumerate(syms)}; N=len(syms); a0,b0='2013-01-01','2019-06-30'
R=pd.DataFrame(C).ffill(limit=10).pct_change(fill_method=None).fillna(0).values.copy(); R[~np.isfinite(R)|(np.abs(R)>3)]=0; spy=pd.Series(z['spy'].astype(float)).pct_change().fillna(0).values
rows=z['rows']; st=np.searchsorted(z['w'],np.arange(len(rows)+1)); wk=np.flatnonzero((d[rows]>=a0)&(d[rows]<=b0)&(np.diff(st)>0)); I,cs=z['i'],z['cost']
rd=lambda f,c:pd.read_csv(f'../data/csv/{f}.csv',keep_default_na=False,na_values=[''],parse_dates=['date']).query("period=='Year'")[['act_symbol','date']+c]
q=rd('income_statement',['gross_profit','net_income']).merge(rd('balance_sheet_assets',['total_assets']),on=['act_symbol','date']).merge(rd('cash_flow_statement',['net_cash_from_operating_activities']),on=['act_symbol','date'],how='left'); q=q[q.act_symbol.isin(si)&(q.total_assets>0)].sort_values('date'); q['av']=q.date+pd.Timedelta(days=105)
allr=t.weekly_rows(d); allr=np.unique(np.r_[allr[(d[allr]<d[rows[wk[0]]])&(d[allr]>='2008-06-01')],rows[wk]]); k0=np.searchsorted(d,pd.Timestamp('2008-06-01')); near,turn,_=t.signals(C[k0:],None,allr-k0); at=np.searchsorted(allr,rows[wk]); EV={}; cost=np.full(N,.0015); cov=[]; base=np.zeros(len(d))
for u,w in enumerate(wk):
    r=slice(st[w],st[w+1]); i=I[r]; day=d[rows[w]]; h=q[(q.av<=day)&(q.date>=day-pd.Timedelta(days=500))].drop_duplicates('act_symbol',keep='last'); h=h.assign(j=h.act_symbol.map(si)).set_index('j').reindex(i); A=h.total_assets.values; m=np.array([pd.Series(x).rank(pct=True).values for x in (h.gross_profit.values/A,h.net_income.values/A,(h.net_cash_from_operating_activities-h.net_income).values/A)]); e=(pd.Series(np.nanmean(m,0)).rank(pct=True).values>.7)&(h.net_income.values>0); cov.append(np.isfinite(A).mean()); cost[i]=cs[r]; a,b=rows[w]+2,min(len(d),(rows[wk[u+1]]+2) if u+1<len(wk) else rows[w]+7); base[a:b]=R[a:b][:,i].mean(1); nr=near[at[u],i]
    for n,x in turn.items(): EV.setdefault(n,[]).append(i[e&nr&x[at[u],i]])
    EV.setdefault('E+N',[]).append(i[e&nr]); EV.setdefault('E',[]).append(i[e])
print('statements known for %.0f%% of stocks'%(100*np.mean(cov))); last=np.where(V.any(0),len(V)-1-np.argmax(V[::-1],0),-1)
for n,ev in EV.items():
    x,size=t.port(ev,rows[wk],26,R,last,np.zeros(N),cost); e=t.ex(x,base,d,a0,b0); f=t.ex(x,spy,d,a0,b0); print('%-10s buys %5d held %3d | minus average %+.1f t %.2f | minus SPY %+.1f t %.2f'%(n,sum(map(len,ev)),np.median(size),5200*e.mean(),nw(e),5200*f.mean(),nw(f)))
