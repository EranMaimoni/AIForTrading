"""The live dynamic strategy (bot 2.0, exact code) over 2018-2026 on the repaired panel with delisted companies.
Step 1 (parallel): signals, groups, state and outcome of every week.  Step 2: weekly weights from what was known then."""
import sys,json,time; sys.path.insert(0,'..')
from multiprocessing import get_context
from pathlib import Path
import numpy as np,pandas as pd
from bot import dynamic as dy
from bot.prices import Panel
Z=None
def setup():
    global Z,DATES,SYMS,COL,SEEN,RK,DAYS,SPY,DEC
    z=np.load('../data/panel_info.npz',allow_pickle=True); Z={k:z[k] for k in ('o','h','l','c','raw','dv','valid')}; DATES=pd.DatetimeIndex(z['dates']); SYMS=list(z['syms']); si={s:k for k,s in enumerate(SYMS)}; COL={s:[si[x] for x in v if x in si] for s,v in json.load(open('../data/columns.json')).items()}; SEEN=np.vstack([np.zeros((1,len(SYMS)),np.int32),np.cumsum(Z['valid'],0,dtype=np.int32)])
    r=pd.read_parquet('../data/rank_all.parquet'); r=r[r.score==2]; RK={d:h.act_symbol.values for d,h in r.groupby('date')}; DAYS=np.array(sorted(RK)); SPY=pd.read_pickle('../data/index.pkl')['SPY'].adj.reindex(DATES).values.astype(float)
    from dec import decision_mask
    DEC=np.flatnonzero(decision_mask(DATES))
def strong(day):
    t=int(DATES.searchsorted(pd.Timestamp(day))); k=np.searchsorted(DAYS,np.datetime64(DATES[t]))-1
    if k<0 or (np.datetime64(DATES[t])-DAYS[k])/np.timedelta64(1,'D')>9: return set()
    out=set()
    for s in RK[pd.Timestamp(DAYS[k])]:
        c=[q for q in COL.get(s,()) if Z['valid'][t,q]]
        if c: out.add(SYMS[max(c,key=lambda q:SEEN[t+1,q]-SEEN[max(0,t-62),q])])
    return out
def one(t):
    a,b=max(0,t-300),min(len(DATES),t+21); q=slice(a,b); V=Z['valid'][q]; keep=np.flatnonzero(V.any(0)); V=V[:,keep]; p=Panel.__new__(Panel); p.sessions=DATES[q]; p.symbols=[SYMS[k] for k in keep]; f=np.where(V,Z['c'][q][:,keep]/Z['raw'][q][:,keep],np.nan).astype(float); p.values={n:np.where(V,Z[g][q][:,keep].astype(float)/f,np.nan) for n,g in dict(open='o',high='h',low='l',close='c').items()}; p.values|={'factor':f,'dollar_volume':np.where(V,Z['dv'][q][:,keep],np.nan)}
    s=pd.DataFrame({'close':SPY[q],'factor':1.0},index=p.sessions); m=dy.Market(p,s,5.0); d=DATES[t]; now=m.week(d,strong(d)); st=m.state(d)
    if now is None or st is None: return None
    who,x,base=now; y=m.outcome(d,who,base) if t+dy.HORIZON<len(DATES) else np.full(len(who),np.nan); return t,keep[who].astype(np.int32),x.astype(np.float32),y.astype(np.float32),st
if __name__=='__main__':
    c=time.time(); setup(); jobs=[t for t in DEC if t>=dy.BARS+25]; ctx=get_context('fork')
    with ctx.Pool(4) as pool: R=[r for r in pool.imap(one,jobs,chunksize=4) if r is not None]
    print('weeks',len(R),DATES[R[0][0]].date(),DATES[R[-1][0]].date(),round(time.time()-c),'s',flush=True)
    base=dy.Memory.load(Path('../memory.npz'),Path('/nonexistent')).table; first=int(DATES[R[0][0]].strftime('%Y%m%d')); old=base[base.session<first]; rows=[dy.Memory.row(DATES[t],st,x.astype(float),y.astype(float)) for t,who,x,y,st in R]; allrows=pd.concat([old,pd.DataFrame(rows)],ignore_index=True); tt=np.r_[np.full(len(old),-10**6),[r[0] for r in R]]
    W=[];I=[];S=[]; w=[]
    for k,(t,who,x,y,st) in enumerate(R):
        known=(tt+dy.HORIZON<=t); mem=dy.Memory(allrows[known].reset_index(drop=True)); wait=[r[4] for r in R[:k] if r[0]+dy.HORIZON>t]; b,_=mem.weights(st,wait); w.append(b); W+= [t]*len(who); I+=who.tolist(); S+=(x@b).tolist()
    np.savez('../data/info_live_dynamic.npz',t=np.array(W,np.int32),i=np.array(I,np.int32),s=np.array(S,np.float32),weights=np.array(w),days=np.array([r[0] for r in R])); print('done',round(time.time()-c),'s')
