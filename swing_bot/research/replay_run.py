"""End-to-end: the real bot code, one run per week on real data, against the research simulator."""
import sys,pickle,json,shutil,time; from pathlib import Path; from datetime import datetime,timezone; from zoneinfo import ZoneInfo
sys.path.insert(0,'..')
import numpy as np,pandas as pd; from bot import run as R, zacks, prices
t=time.time(); keep,spy,failed=pickle.load(open('../data/replay.pkl','rb')); keep={s:x for s,x in keep.items() if x is not None and s!='SPY'}
r=pd.read_parquet('../data/rank1.parquet'); r['date']=pd.to_datetime(r.date); LISTS={d:set(h.act_symbol) for d,h in r.groupby('date')}
def lists(before,days):
    b=pd.Timestamp(before); return {d:s for d,s in LISTS.items() if b-pd.Timedelta(days=days)<=d<b and len(s)>=zacks.MIN_ROWS}
def load(symbols,start,end,workers=6,benchmark='SPY'):
    a,b=pd.Timestamp(start),pd.Timestamp(end); cut={}
    for s in symbols:
        x=keep.get(s)
        if x is None: continue
        y=x[(x.index>=a)&(x.index<=b)]
        if len(y): cut[s]=y
    q=spy[(spy.index>=a)&(spy.index<=b)]; return prices.Panel(cut,q.index),q,[]
R.load_panel=load; zacks.snapshots=lists
full=R.dynamic.Memory.load.__func__   # below: only the weeks whose outcome was known before the replay starts; the bot has to learn the others itself
class Mem(R.dynamic.Memory):
    @classmethod
    def load(cls,base,added):
        b=full(R.dynamic.Memory,base,added.parent/'none.csv').table; b=b[b.session<=20260804]; return R.dynamic.Memory(pd.concat([b,pd.read_csv(added)],ignore_index=True) if added.exists() else b)
R.dynamic.Memory.load=Mem.load
cfg=json.loads((R.ROOT/'config.json').read_text()); cfg['groups']['random']['count']=20; uni=pd.read_csv(R.ROOT/'universe.csv',keep_default_na=False); D=Path('../data/replay_state'); shutil.rmtree(D,ignore_errors=True); D.mkdir()
ny=ZoneInfo('America/New_York'); days=pd.date_range('2026-09-08','2026-12-22',freq='7D')
for d in list(days)+[pd.Timestamp('2026-12-28')]:
    st=R.run(datetime(d.year,d.month,d.day,18,0,tzinfo=ny),D,cfg,uni); print(d.date(),st['decisions'],st['last_session'],len(st['books'][0]['positions']),round(st['books'][0]['equity'],2),round(time.time()-t),flush=True)
print((D/'REPORT.md').read_text())
