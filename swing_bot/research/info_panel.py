"""Prices for the second protocol: today's companies (Yahoo) plus every other company that ever had a rank or is known to be delisted (full DoltHub table)."""
import json,os,sys,time
import numpy as np,pandas as pd
import mkpx
START='2016-11-01'
BREAKS=[('ARNC','2020-04-01'),('TCF','2019-08-01')]          # the ticker passed to another company without a gap
WRONG=[('TCF','2018-11-02','2018-11-05')]                    # rows of another company
def rows(names,cache='../data/other_ohlcv.parquet'):
    if os.path.exists(cache) and '--fast' in sys.argv: return pd.read_parquet(cache)
    out=[]
    for c in pd.read_csv('../data/csv/ohlcv.csv',usecols=['date','act_symbol','open','high','low','close','volume'],dtype={'act_symbol':str},keep_default_na=False,na_values=[''],chunksize=4_000_000): out.append(c[(c.date>=START)&c.act_symbol.isin(names)])
    d=pd.concat(out,ignore_index=True).rename(columns=dict(act_symbol='sym',open='o',high='h',low='l',close='c',volume='v')); d['date']=pd.to_datetime(d.date); d.to_parquet(cache); return d
def segments(d,gap=30):
    """a ticker that disappears for more than a month and returns is treated as a new company"""
    d=d.sort_values(['sym','date']); new=(d.date.diff().dt.days>gap)&(d.sym==d.sym.shift())
    for s,x in BREAKS: b=d.sym.str.split('~').str[0].eq(s)&(d.date>=x); new|=b&~b.shift(fill_value=False)
    d['seg']=new.astype(int).groupby(d.sym).cumsum(); return d
def unadjusted_splits(P,syms,dates):
    """Yahoo sometimes reports a split before it has adjusted the older prices: the adjusted series then jumps by the split ratio"""
    k=P['raw']/P['c']; fixed=[]
    with np.errstate(all='ignore'): q=k[:-1]/k[1:]; r=P['o'][1:]/P['c'][:-1]
    for t,j in zip(*np.nonzero((np.abs(np.log(q))>0.35)&np.isfinite(r))):
        if abs(np.log(r[t,j]*q[t,j]))<0.25*abs(np.log(q[t,j])):
            f=q[t,j]
            for x in 'ohlc': P[x][:t+1,j]/=f
            P['raw'][:t+1,j]/=f; fixed.append((syms[j],str(dates[t+1].date()),round(float(f),2)))
    # the same, when a halted day lies between the two prices
    c=pd.DataFrame(P['c']).ffill(limit=5).values; kk=pd.DataFrame(k).ffill(limit=5).values
    with np.errstate(all='ignore'): q=kk[:-1]/kk[1:]; r=P['o'][1:]/c[:-1]
    for t,j in zip(*np.nonzero((np.abs(np.log(q))>0.35)&np.isfinite(r)&~np.isfinite(P['c'][:-1]))):
        if abs(np.log(r[t,j]*q[t,j]))<0.25*abs(np.log(q[t,j])):
            f=q[t,j]
            for x in 'ohlc': P[x][:t+1,j]/=f
            P['raw'][:t+1,j]/=f; fixed.append((syms[j],str(dates[t+1].date()),round(float(f),2)))
    print('Yahoo splits that were not adjusted',len(fixed),fixed)
def current(dates):
    """today's companies: the old panel plus the ones the name filter had dropped"""
    z=np.load('../data/panel.npz',allow_pickle=True); syms=list(z['syms']); d=pd.read_parquet('../data/yahoo_extra.parquet'); d=d[d.date.isin(dates)&d[['o','h','l','c']].gt(0).all(axis=1)].copy(); k=(d.adj/d.c).astype('float32'); d['raw']=d.c*d.sf; d['dv']=d.c*d.v
    for x in 'ohlc': d[x]=d[x]*k
    new=sorted(d.sym.unique()); r=pd.Series(np.arange(len(dates)),index=dates).loc[d.date].values; c=d.sym.map({s:j for j,s in enumerate(new)}).values; P={}
    for x in ('o','h','l','c','raw','dv'): m=np.full((len(dates),len(new)),np.nan,np.float32); m[r,c]=d[x].values; P[x]=np.hstack([z[x],m])
    syms=np.array(syms+new,dtype=object); unadjusted_splits(P,syms,dates); return syms,P
def main():
    t=time.time(); f=lambda p:pd.read_csv(p,keep_default_na=False,na_values=['']); dead,miss=f('../data/dead.csv'),f('../data/missing.csv'); life=pd.concat([dead[['sym','first','last']],miss[['sym','first','last']]]); life['first']=pd.to_datetime(life['first'],format='mixed'); life['last']=pd.to_datetime(life['last'],format='mixed'); life=life.groupby('sym').agg({'first':'min','last':'max'}); d=rows(set(life.index)); print('rows',len(d),'names',d.sym.nunique(),round(time.time()-t),'s')
    for k in 'ohlcv': d[k]=pd.to_numeric(d[k],errors='coerce')
    d=d[(d[['o','h','l','c']]>0).all(axis=1)&(d.v>=0)].drop_duplicates(['sym','date']); d=d[d.date<=d.sym.map(life['last'])+pd.Timedelta(days=10)]
    for s,a,b in WRONG: d=d[~((d.sym==s)&(d.date>=a)&(d.date<=b))]
    d=segments(d); e=d.groupby(['sym','seg']).date.agg(['min','max','size']).reset_index(); e=e[(e['max']>=e.sym.map(life['first'])-pd.Timedelta(days=5))&(e['min']<=e.sym.map(life['last']))&(e['size']>=20)]; d=d.merge(e[['sym','seg']],on=['sym','seg'])
    dates=pd.DatetimeIndex(np.load('../data/panel.npz',allow_pickle=True)['dates']); syms,z=current(dates); k=dates>=START; print('current companies',len(syms))
    d=mkpx.separate(d,dates,syms,z['raw'],z['dv']); d=segments(d.drop(columns='seg')); d['sym']=np.where(d.seg>0,d.sym+'~'+(d.seg+1).astype(str),d.sym); d,bad=mkpx.drop_dupes(d.drop(columns='seg'),dates,syms,z['raw'],z['dv'])
    x=mkpx.adjust(d,splits='../data/full_splits.csv',dividends='../data/full_dividends.csv'); h=mkpx.haircuts(x,dates[-1]); h.to_csv('../data/hair_info.csv',index=False)
    ti=pd.Series(np.arange(len(dates)),index=dates); x=x[x.date.isin(ti.index)].sort_values(['sym','date']); x['t']=ti.loc[x.date].values; names=sorted(x.sym.unique()); ix={s:j for j,s in enumerate(names)}; dd=dates[k]; off=np.flatnonzero(k)[0]; r=x.t.values-off; ok=r>=0; r=r[ok]; x=x[ok]; c=x.sym.map(ix).values; P={}
    for f in ('o','h','l','c','raw','dv'): m=np.full((len(dd),len(names)),np.nan,np.float32); m[r,c]=x[f].values; P[f]=np.hstack([z[f][k],m])
    P['h']=np.fmax(P['h'],np.fmax(P['o'],P['c'])); P['l']=np.fmin(P['l'],np.fmin(P['o'],P['c'])); hc=h.set_index('sym').hair.reindex(names).fillna(0).values; allsyms=np.r_[syms,np.array(names,dtype=object)]
    # ticker of the ranking table -> every column that ever carried it
    rn=pd.read_csv('../data/renames.csv',keep_default_na=False); C={}
    for s in allsyms: C.setdefault(s.split('~')[0].replace('.old',''),[]).append(s)
    for a,b in list(zip(rn.iloc[:,0],rn.iloc[:,1]))+[(a.split('~')[0].replace('.old',''),str(b)) for a,b in bad.items()]:
        if a and b not in C.setdefault(a,[]): C[a].append(b)
    json.dump(C,open('../data/columns.json','w')); np.savez('../data/panel_info.npz',current=len(syms),valid=np.isfinite(P['o'])&np.isfinite(P['c']),dates=dd.values,syms=allsyms,hair=np.r_[np.zeros(len(syms)),hc].astype(np.float32),**P); print('panel',P['c'].shape,'added companies',len(names),'with a distress haircut',int((hc>0).sum()),round(time.time()-t),'s')
if __name__=='__main__': main()
