"""the live dynamic strategy against the research arrays, on real past weeks"""
import sys,time; sys.path.insert(0,'..')
import numpy as np,pandas as pd; from bot import dynamic as dy; from bot.prices import Panel; import rounds_memory as rm, rounds_dynamic as rd; from rounds import Data
z=np.load('../data/panel95.npz',allow_pickle=True); syms=z['syms']; dates=pd.DatetimeIndex(z['dates']); T,D=rm.table(); cols=[D.names.index(s) for s in dy.SIGNALS]; P=np.load('../data/live_candidates.npz')['RU_without_season']; V=z['valid']
F={'open':'o','high':'h','low':'l','close':'c'}
raw=pd.read_parquet('../data/rank1.parquet'); 
def panel(a,b):
    q=slice(a,b); p=Panel.__new__(Panel); p.sessions=dates[q]; p.symbols=list(syms); p._row={d:k for k,d in enumerate(p.sessions)}; p._col={s:k for k,s in enumerate(p.symbols)}; k=np.where(V[q],z['c'][q]/z['raw'][q],np.nan).astype(float)
    p.values={f:np.where(V[q],z[g][q].astype(float)/k,np.nan) for f,g in F.items()}; p.values|={'factor':k,'split':np.ones_like(k),'dividend':np.zeros_like(k),'dollar_volume':np.where(V[q],z['dv'][q],np.nan)}
    s=pd.DataFrame({'open':D.spy[q],'high':D.spy[q],'low':D.spy[q],'close':D.spy[q],'factor':1.0,'split':1.0,'dividend':0.0,'dollar_volume':1e9},index=p.sessions); return p,s
SB=D.X  # only to know which names were on the list
member={w:set(syms[D.i[D.start[w]:D.start[w+1]]][Data(20).X[D.start[w]:D.start[w+1],10]>0.25]) for w in ()}
base=Data(20)
def lists(day):
    w=int(np.searchsorted(D.week_date,day)); r=slice(base.start[w],base.start[w+1]); x=base.X[r,10]; return set(syms[base.i[r]][x>0.2]) if len(x) and x.max()>0.2 else set()
for w in [int(a) for a in sys.argv[1:]] or [700,1300,1560,1660]:
    t=D.rows[w]; p,s=panel(max(0,t-320),t+1); mem=dy.Memory(T[T.session<int(D.week_date[w-6].strftime('%Y%m%d'))].reset_index(drop=True)); c=time.time(); sc,new,info=dy.score(p,s,dates[t],lists,mem,5.0); c=time.time()-c
    r=slice(D.start[w],D.start[w+1]); a=pd.Series(P[r],index=syms[D.i[r]]); m=dy.Market(p,s,5.0); who,x,b=m.week(dates[t],lists(dates[t])); j=pd.Series(np.arange(len(a)),index=a.index).reindex(m.symbols[who]); same=set(a.index)==set(sc.index)
    dx=np.abs(D.X[r][:,cols][j.values]-x).max() if same else np.nan; rows=[k for k in range(len(new))]; ref=T.set_index('session'); dn=max(np.abs(np.array([new[k][q] for q in dy.COLUMNS[1:]])-ref.loc[new[k]['session'],dy.COLUMNS[1:]].values).max() for k in rows)
    top=lambda q:q.sort_values(ascending=False,kind='stable').index[:15].tolist(); print(dates[t].date(),'same universe',same,len(sc),'| signals max diff %.1e'%dx,'| new weeks',[int(n['session']) for n in new],'sums max diff %.1e'%dn,'| score corr %.7f'%a.corr(sc),'| same 15 best in order',top(a)==top(sc),'| secs %.1f'%c,info['years'],info['weeks'])
