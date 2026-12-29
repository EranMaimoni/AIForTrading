"""Daily history 1995-2009 for the current names that were already trading by January 2010 (ends 2010-01-15 so the join can be checked)."""
import numpy as np,pandas as pd,os,time; from concurrent.futures import ThreadPoolExecutor; from yahoo import fetch
z=np.load('../data/panel.npz',allow_pickle=True); syms=z['syms'][np.isfinite(z['c'][:15]).any(0)]; os.makedirs('../data/old',exist_ok=True); t=time.time(); B=250; bad={}
def one(s): return s,*fetch(s,'1995-01-01','2010-01-16')
for i in range(0,len(syms),B):
    f=f'../data/old/b{i:05d}.parquet'
    if os.path.exists(f): continue
    out=[]
    with ThreadPoolExecutor(6) as x:
        for s,st,df in x.map(one,syms[i:i+B]):
            if df is None or not len(df): bad[s]=st; continue
            df=df.astype('float32'); df['sym']=s; df.index.name='date'; out.append(df.reset_index())
    pd.concat(out,ignore_index=True).to_parquet(f); print(i+B,'/',len(syms),'bad',len(bad),round(time.time()-t),flush=True)
o={}
for s in ('SPY','^IRX','^GSPC'): st,o[s]=fetch(s,'1995-01-01','2010-01-16'); print(s,st,len(o[s]))
pd.to_pickle(o,'../data/index_old.pkl'); print('DONE',list(bad.items())[:5])
