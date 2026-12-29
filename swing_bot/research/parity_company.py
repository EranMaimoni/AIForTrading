"""The live information strategy against the research scores, on real past weeks. Local tables stand in for the download."""
import sys,time,json; sys.path.insert(0,'..')
import numpy as np,pandas as pd
import info_dynamic as Q
from bot import company as co,dynamic as dy
from bot.prices import Panel
Q.setup(); E=pd.read_parquet('../data/eps_estimate.parquet'); SA=pd.read_parquet('../data/sales_estimate.parquet'); RK=pd.read_parquet('../data/rank_all.parquet'); VH=pd.read_parquet('../data/vol_hist.parquet')[['date','act_symbol','hv_current','iv_current']].dropna(); VH=VH[(VH.hv_current>0)&(VH.iv_current>0)]; EH=pd.read_csv('../data/csv/eps_history.csv',keep_default_na=False,na_values=['']).dropna(); EH['period_end_date']=pd.to_datetime(EH.period_end_date)
SP=pd.read_csv('../data/full_splits.csv',keep_default_na=False); SP['d']=pd.to_datetime(SP.ex_date.astype(str).str[:10]); z=np.load('../data/info.npz',allow_pickle=True); pred=np.load('../data/info_pred.npz')['S']; days=sorted(RK.date.unique()); vd=np.array(sorted(VH.date.unique()))
def name(t,s):
    c=[k for k in Q.COL.get(s,()) if Q.Z['valid'][t,k]]; return None if not c else Q.SYMS[max(c,key=lambda k:Q.SEEN[t+1,k]-Q.SEEN[max(0,t-62),k])]
def facts(t):
    d=Q.DATES[t]; m={}; N=lambda s:m.setdefault(s,name(t,s) or '?'+s); near=[pd.Timestamp(x) for x in days if d-pd.Timedelta(weeks=15)<=x<d]; old=[pd.Timestamp(x) for x in days if d-pd.Timedelta(weeks=54)<=x<d-pd.Timedelta(weeks=47)+pd.Timedelta(days=1)]; back={w:co.newest(near,d-pd.Timedelta(weeks=w)) for w in (0,4,12)}
    def fr(T,x,cols): h=T[(T.date==x)&(T.period!='Current Quarter')]; return pd.DataFrame({'symbol':[N(s) for s in h.act_symbol],'end':h.period_end_date.values,**{c:h[c].values for c in cols}})
    r=RK[RK.date==back[0]]; q=E[(E.period=='Current Quarter')&E.date.isin(near+old)]; v=VH[VH.date==vd[np.searchsorted(vd,np.datetime64(d))-1]]; eh=EH[EH.period_end_date>=d-pd.Timedelta(days=330)]
    return co.Facts({N(s):int(x) for s,x in zip(r.act_symbol,r.score)},{w:fr(E,x,['consensus','recent']) for w,x in back.items()},{w:fr(SA,back[w],['consensus']) for w in (0,12)},{pd.Timestamp(x):{N(s):e for s,e in zip(h.act_symbol,h.period_end_date)} for x,h in q.groupby('date')},{(N(s),e):a-b for s,e,a,b in zip(eh.act_symbol,eh.period_end_date,eh.reported,eh.estimate)},{N(s):i/h for s,h,i in zip(v.act_symbol,v.hv_current,v.iv_current)},back[0],back),m
W=np.searchsorted(z['w'],np.arange(len(z['rows'])+1)); wd=Q.DATES[z['rows']]
for day in sys.argv[1:] or ['2020-05-12','2022-08-09','2024-11-05','2026-06-09','2026-12-22']:
    w=int(np.searchsorted(wd,pd.Timestamp(day))); t=z['rows'][w]; q=slice(t-330,t+1); V=Q.Z['valid'][q]; k=np.flatnonzero(V.any(0)); V=V[:,k]; f=np.where(V,Q.Z['c'][q][:,k]/np.where(V,Q.Z['raw'][q][:,k],1),np.nan).astype(float); p=Panel.__new__(Panel); p.sessions=Q.DATES[q]; p.symbols=[Q.SYMS[j] for j in k]
    p.values={n:np.where(V,Q.Z[g][q][:,k].astype(float)/f,np.nan) for n,g in dict(open='o',high='h',low='l',close='c').items()}; p.values|={'factor':f,'dollar_volume':np.where(V,Q.Z['dv'][q][:,k],np.nan)}; m=dy.Market(p,pd.DataFrame({'close':Q.SPY[q],'factor':1.0},index=p.sessions),5.0); F,nm=facts(t); sp=np.ones(V.shape); col={s:j for j,s in enumerate(p.symbols)}
    for s,d in zip(SP.sym,SP.d):
        j=col.get(nm.get(s)); r=p.sessions.searchsorted(d)
        if j is not None and 0<=r<len(p.sessions) and d>=p.sessions[0]: sp[r,j]=2
    c=time.time(); sc=co.score(m,wd[w],F,sp); r=slice(W[w],W[w+1]); a=pd.Series(pred[r],index=np.array(Q.SYMS,dtype=object)[z['i'][r]]); com=a.index.intersection(sc.index); tr=m.row(wd[w]); who=co.universe(m,tr,F.rank); x=np.nan_to_num(np.column_stack([dy._rank(v) for v in co.measure(m,tr,F,who,sp).T])); ref=pd.DataFrame(z['Xraw'][r][:,:9],index=a.index).reindex(m.symbols[who]); diff=[round(float(np.nanmean(np.abs(ref.values[:,j]-x[:,j])>.02)),3) for j in range(9)]
    print(wd[w].date(),'common stocks',len(com),'corr %.4f'%a[com].corr(sc[com]),'same of 15 best',len(set(a.sort_values(ascending=False).index[:15])&set(sc.index[:15])),'of 200',len(set(a.sort_values(ascending=False).index[:200])&set(sc.index[:200])),'share of stocks that differ per signal',dict(zip(co.SIGNALS,diff)),'%.1fs'%(time.time()-c))
