"""Assemble the delisted companies: parse day files, undo splits/dividends, separate reused tickers, drop duplicates of survivors, set delisting haircut."""
import pandas as pd, numpy as np, json, glob, os, sys
def dead_rows(days=None):
    dead=pd.read_csv('../data/dead.csv',keep_default_na=False,na_values=['']); dead['first']=pd.to_datetime(dead['first'],format='mixed'); dead['last']=pd.to_datetime(dead['last'],format='mixed'); D=dead.set_index('sym'); keep=set(D.index); out=[]
    for f in sorted(glob.glob('../data/deadday/*.json')):
        ds=os.path.basename(f)[:10]
        if days is not None and ds not in days: continue
        x=json.load(open(f))['x']
        if not x: continue
        out+=[(ds,*r) for r in json.loads(x) if r[0] in keep]
    d=pd.DataFrame(out,columns=['date','sym','o','h','l','c','v']); d['date']=pd.to_datetime(d.date)
    for k in 'ohlcv': d[k]=pd.to_numeric(d[k],errors='coerce')
    d=d.merge(D[['first','last']],left_on='sym',right_index=True); d=d[(d.date>=d['first'])&(d.date<=d['last'])].drop(columns=['first','last'])
    d=d[(d[['o','h','l','c']]>0).all(axis=1)&(d.v>=0)].drop_duplicates(['sym','date']); return d,dead
def separate(d,dates,syms,raw,dv):
    """rows equal to the current company of that ticker belong to the survivor, not to the dead one; reused tickers get the suffix .old"""
    si={s:k for k,s in enumerate(syms)}; ti=pd.Series(np.arange(len(dates)),index=dates); d=d[d.date.isin(ti.index)].copy(); t=ti.loc[d.date].values; i=np.array([si.get(s,-1) for s in d.sym])
    y=np.where(i>=0,raw[t,np.maximum(i,0)],np.nan); same=np.abs(y/d.c.values-1)<0.02; print('rows that belong to a survivor',int(same.sum())); d=d[~same]; ru=d.sym.isin(si); d.loc[ru,'sym']=d.sym[ru]+'.old'; return d
def drop_dupes(d,dates,syms,raw,dv):
    """same close and volume as a survivor on most days -> it is only a renamed ticker"""
    ti=pd.Series(np.arange(len(dates)),index=dates); bad={}
    rng=np.random.default_rng(0)
    for s,h in d.groupby('sym'):
        x=h if len(h)<=12 else h.iloc[np.sort(rng.choice(len(h),12,replace=False))]; c=[]
        for q in x.itertuples():
            t=ti[q.date]; p=raw[t]; m=np.flatnonzero((np.abs(p-q.c)<0.006*max(1,q.c/100))&(np.abs(dv[t]/raw[t]/max(q.v,1)-1)<0.03)); c+=list(m)
        vc=pd.Series(c,dtype=object).value_counts()
        if len(vc) and vc.iloc[0]>=0.6*len(x): bad[s]=syms[vc.index[0]]
    print('dropped as duplicates of survivors',len(bad),dict(list(bad.items())[:12])); return d[~d.sym.isin(bad)],bad
def adjust(d,maxgap=4,splits='../data/all_splits.csv',dividends='../data/all_dividends.csv'):
    """total-return adjusted o,h,l,c in the panel's convention; splits applied only when the price really jumped by about that ratio"""
    sp=pd.read_csv(splits,keep_default_na=False,na_values=['']); sp['ex_date']=pd.to_datetime(sp.ex_date); sp['r']=pd.to_numeric(sp.to_factor)/pd.to_numeric(sp.for_factor); SP={s:h for s,h in sp.groupby('sym')}
    DV={}
    if os.path.exists(dividends):
        dd=pd.read_csv(dividends,keep_default_na=False,na_values=['']); dd['ex_date']=pd.to_datetime(dd.ex_date); dd['amount']=pd.to_numeric(dd.amount); DV={s:h for s,h in dd.groupby('sym')}
    out=[]; ns=nd=0; odd=[]
    for s,h in d.groupby('sym'):
        h=h.sort_values('date').copy(); b=s.split('~')[0].replace('.old',''); f=np.ones(len(h)); dt=h.date.values; c=h.c.values
        for q in (SP[b].itertuples() if b in SP else []):
            k=np.searchsorted(dt,np.datetime64(q.ex_date))
            if 0<k<len(h) and q.r>0 and q.r!=1:
                j=c[k-1]/h.o.values[k]
                gap=(dt[k]-dt[k-1])/np.timedelta64(1,'D'); tol=0.45 if abs(np.log(q.r))>0.1 else 0.1
                # bars far apart: the price also moved, so the split counts when it explains the jump better than no split
                if abs(np.log(j/q.r))<max(tol,abs(np.log(j)) if gap>5 else 0): f[:k]/=q.r; ns+=1
                else: odd.append((s,str(q.ex_date.date()),round(q.r,3),round(j,3)))
        for q in (DV[b].itertuples() if b in DV else []):
            k=np.searchsorted(dt,np.datetime64(q.ex_date))
            if 0<k<len(h) and (0<q.amount<0.6*c[k-1] or (0<q.amount<0.98*c[k-1] and h.o.values[k]<c[k-1]-0.6*q.amount)): f[:k]*=1-q.amount/c[k-1]; nd+=1
        h['raw']=h.c; h['dv']=h.c*h.v
        for x in 'ohlc': h[x]=h[x]*f
        out.append(h[['date','sym','o','h','l','c','raw','dv']])
    print('splits applied',ns,'dividends applied',nd,'split records not visible in price',len(odd),odd[:8]); return pd.concat(out,ignore_index=True)
def haircuts(z,last_market_day):
    """merger-like endings keep the last price; distressed endings lose half of it"""
    R=[]
    for s,h in z.groupby('sym'):
        h=h.sort_values('date'); l=h.iloc[-1]; ref=h[h.date>=l.date-pd.Timedelta(days=120)].c.max(); alive=l.date>=last_market_day-pd.Timedelta(days=20)
        distress=(l.raw<2) or (l.c/ref<0.4); R.append((s,l.date.date(),round(l.raw,2),round(l.c/ref,2),0.0 if alive or not distress else 0.5))
    return pd.DataFrame(R,columns=['sym','last','raw','vs_high','hair'])
def main(days=None,out='../data/dead_px.parquet'):
    z=np.load('../data/panel.npz',allow_pickle=True); dates=pd.DatetimeIndex(z['dates']); syms=z['syms']; raw=z['raw']; dv=z['dv']
    d,dead=dead_rows(days); print('rows',len(d),'names',d.sym.nunique(),'days',d.date.nunique()); d=separate(d,dates,syms,raw,dv); d,bad=drop_dupes(d,dates,syms,raw,dv)
    n=d.groupby('sym').size(); d=d[d.sym.isin(n[n>=(5 if days is not None else 20)].index)]; a=adjust(d); a.to_parquet(out,index=False); h=haircuts(a,dates[-1]); h.to_csv('../data/hair.csv',index=False); print('final names',a.sym.nunique(),'rows',len(a)); print('distressed',int((h.hair>0).sum()),h[h.hair>0].head(12).to_string()); return a,h
if __name__=='__main__': main()
