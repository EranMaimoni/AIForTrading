"""Yahoo history for the ranked companies that still trade and that my name filter had dropped."""
import time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from yahoo import fetch
m=pd.read_csv('../data/missing.csv',keep_default_na=False); m['last']=pd.to_datetime(m['last']); have=set(map(str,__import__('numpy').load('../data/panel.npz',allow_pickle=True)['syms'])); s=[x for x in m.sym[m['last']>='2026-12-10'] if x not in have]; print(len(s),'to fetch'); t=time.time()
with ThreadPoolExecutor(6) as x: r=list(x.map(lambda k:(k,*fetch(k,'2010-01-01','2026-12-29')),s))
out=[]; bad=[]
for k,st,d in r:
    if d is None or not len(d): bad.append((k,st)); continue
    d=d.astype('float32'); d['sym']=k; d.index.name='date'; out.append(d.reset_index())
o=pd.concat(out,ignore_index=True); o.to_parquet('../data/yahoo_extra.parquet'); print('got',o.sym.nunique(),'no data',bad,round(time.time()-t),'s'); print(o.columns.tolist()); g=o.groupby('sym').date.agg(['min','max','size']); print(g[g['max']<'2026-12-24'])
