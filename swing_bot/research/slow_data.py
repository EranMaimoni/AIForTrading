"""Scores of protocol 8 for every row of the weekly table (1000 stocks a week). Statements count only 75 days after a quarter, 105 after a fiscal year."""
import numpy as np,pandas as pd,json
def load():
    R=lambda t,c:pd.read_csv(f'../data/csv/{t}.csv',keep_default_na=False,na_values=[''],parse_dates=['date'],usecols=['act_symbol','date','period']+c)
    I=R('income_statement',['sales','gross_profit','income_after_depreciation_and_amortization','net_income','average_shares']).rename(columns={'income_after_depreciation_and_amortization':'op'}); B=R('balance_sheet_assets',['total_assets']); C=R('cash_flow_statement',['net_cash_from_operating_activities','property_and_equipment','net_income']); C.columns=['s','date','period','ni_y','cfo','capex'] if list(C.columns)[3]=='net_income' else C.columns
    return I,B,C
def quarters(I,B,splits):
    """one row per company and quarter: twelve-month sums, a year ago, shares in the units of the day of the statement"""
    ye=set(zip(I[I.period=='Year'].act_symbol,I[I.period=='Year'].date)); q=I[I.period=='Quarter'].merge(B[B.period=='Quarter'][['act_symbol','date','total_assets']],on=['act_symbol','date'],how='left').sort_values(['act_symbol','date']); g=q.groupby('act_symbol'); span=(q.date-g.date.shift(3)).dt.days; ok=(span>=250)&(span<=300)
    for c in('sales','gross_profit','op','net_income'): q[c+'4']=g[c].transform(lambda x:x.rolling(4).sum()).where(ok)
    year=(q.date-g.date.shift(4)).dt.days.between(350,380)
    for c in('sales4','op4','total_assets','average_shares'): q[c+'_y']=q.groupby('act_symbol')[c].shift(4).where(year)
    q['prev']=g.average_shares.shift(1); q['avail']=q.date+pd.to_timedelta([105 if k in ye else 75 for k in zip(q.act_symbol,q.date)],unit='D')
    # splits after the statement: were they already counted in it?
    done=[]
    for s,d,a,p in zip(q.act_symbol,q.date,q.average_shares,q.prev):
        f=1.
        for ex,k in splits.get(s,()):
            if d<ex<=d+pd.Timedelta(days=120) and a>0 and p>0 and abs(np.log(a/p)-np.log(k))<.4*abs(np.log(k)): f*=k
        done.append(f)
    q['done']=done; return q
def rank(x):
    r=pd.Series(x).replace([np.inf,-np.inf],np.nan).rank(pct=True).values-.5; return r
def mean(*a): m=np.array(a); n=np.isfinite(m).sum(0); return np.where(n>0,np.nansum(m,0)/np.maximum(n,1),np.nan)
def main():
    z=np.load('../data/info.npz',allow_pickle=True); P=np.load('../data/panel_info.npz',allow_pickle=True); syms=list(P['syms']); dates=pd.DatetimeIndex(P['dates']); V=P['valid']; C=pd.DataFrame(np.where(V,P['c'],np.nan)).ffill(limit=5).values; raw=P['raw']; T,N=C.shape
    sp=pd.read_csv('../data/all_splits.csv',keep_default_na=False); sp['ex']=pd.to_datetime(sp.ex_date.str[:10]); SP={s:[(e,a/b) for e,a,b in zip(h.ex,h.to_factor,h.for_factor) if a>0 and b>0 and a!=b] for s,h in sp.groupby('sym')}
    I,B,_=load(); q=quarters(I,B,SP); cf=pd.read_csv('../data/csv/cash_flow_statement.csv',keep_default_na=False,na_values=[''],parse_dates=['date']); cf=cf[cf.period=='Year'].merge(B[B.period=='Year'][['act_symbol','date','total_assets']],on=['act_symbol','date'],how='left'); cf['avail']=cf.date+pd.Timedelta(days=105); cf=cf.sort_values('avail'); q=q.sort_values('avail')
    si={s:k for k,s in enumerate(syms)}; COL={s:[si[x] for x in v if x in si] for s,v in json.load(open('../data/columns.json')).items()}; seen=np.vstack([np.zeros((1,N),np.int32),np.cumsum(V,0,dtype=np.int32)]); start=np.searchsorted(z['w'],np.arange(len(z['rows'])+1)); names=['F','T','value','quality','growth','discipline','ep','cover']; out={k:np.full(len(z['w']),np.nan,np.float32) for k in names}; up=np.zeros(len(z['w']),bool)
    def col(t,s): c=[k for k in COL.get(s,()) if V[t,k]]; return -1 if not c else max(c,key=lambda k:seen[t+1,k]-seen[max(0,t-62),k])
    for w,t in enumerate(z['rows']):
        r=slice(start[w],start[w+1]); i=z['i'][r]; d=dates[t]
        if not len(i): continue
        c=C[max(0,t-252):t+1][:,i]; out['T'][r]=mean(rank(c[-22]/c[0]-1),rank(c[-1]/np.nanmean(c[-200:],0)),rank(c[-1]/np.nanmax(c,0))); up[r]=c[-1]>np.nanmean(c[-200:],0)
        if d<pd.Timestamp('2018-01-01'): continue
        h=q[(q.avail<=d)&(q.date>=d-pd.Timedelta(days=230))].drop_duplicates('act_symbol',keep='last'); y=cf[(cf.avail<=d)&(cf.date>=d-pd.Timedelta(days=500))].drop_duplicates('act_symbol',keep='last')
        fac=np.array([np.prod([k for ex,k in SP.get(s,()) if e<ex<=d])/ (dn if dn!=1 and any(e<ex<=d for ex,k in SP.get(s,())) else 1) for s,e,dn in zip(h.act_symbol,h.date,h.done)]) if len(h) else np.array([])
        # counted in the statement, but the split itself is still ahead: the price is still in the old units
        early=np.array([dn if dn!=1 and not any(e<ex<=d for ex,k in SP.get(s,())) else 1 for s,e,dn in zip(h.act_symbol,h.date,h.done)]) if len(h) else np.array([])
        h=h.assign(shares=h.average_shares*fac/early,j=[col(t,s) for s in h.act_symbol]); h=h[h.j>=0].drop_duplicates('j').set_index('j').reindex(i); y=y.assign(j=[col(t,s) for s in y.act_symbol]); y=y[y.j>=0].drop_duplicates('j').set_index('j').reindex(i); cap=raw[t,i]*h.shares.values; cap=np.where(cap>1e7,cap,np.nan); a=np.where(h.total_assets>0,h.total_assets,np.nan)
        ep=h.net_income4.values/cap; fcf=(y.net_cash_from_operating_activities+y.property_and_equipment).values/cap; ya=np.where(y.total_assets>0,y.total_assets,np.nan); s4=np.where(h.sales4>0,h.sales4,np.nan); sy=np.where(h.sales4_y>0,h.sales4_y,np.nan)
        # a year ago the shares were in older units: undo the splits in between
        yr=np.array([np.prod([k for ex,k in SP.get(s,()) if e-pd.Timedelta(days=365)<ex<=e]) if isinstance(s,str) else 1. for s,e in zip(h.act_symbol,h.date)]); gs=h.average_shares.values/(h.average_shares_y.values*yr*np.where(h.done.notna(),h.done,1)); gs=np.where((gs>.5)&(gs<3),gs,np.nan)
        G=dict(value=mean(rank(ep),rank(fcf)),quality=mean(rank(h.gross_profit4.values/a),rank(h.net_income4.values/a),rank((y.net_cash_from_operating_activities-y.net_income).values/ya)),growth=mean(rank(s4/sy-1),rank(h.op4.values/s4-h.op4_y.values/sy)),discipline=mean(rank(-(a/h.total_assets_y.values-1)),rank(-gs)))
        for k,v in G.items(): out[k][r]=v
        out['F'][r]=np.nan_to_num(np.array([rank(v) for v in G.values()])).mean(0); out['ep'][r]=ep; out['cover'][r]=np.isfinite(ep)
    S=np.load('../data/info_pred.npz')['S']; out['A']=np.full(len(S),np.nan,np.float32)
    for w in range(len(z['rows'])):
        r=slice(start[w],start[w+1])
        if start[w+1]>start[w]: out['A'][r]=rank(S[r]); out['F'][r]=rank(out['F'][r]); out['T'][r]=rank(out['T'][r])
    np.savez('../data/slow.npz',up=up,**out)
    wd=dates[z['rows']]
    for y in range(2019,2027): m=(wd.year.values[z['w']]==y); print(y,'with a profit figure %.0f%%'%(100*np.nanmean(out['cover'][m])),'median profit/price %.3f'%np.nanmedian(out['ep'][m]),'beyond 0.5: %.1f%%'%(100*np.nanmean(np.abs(out['ep'][m][np.isfinite(out['ep'][m])])>.5)))
    for s,dd in (('NVDA','2024-06-04'),('NVDA','2024-08-20'),('CMG','2024-06-18'),('CMG','2024-07-16'),('AAPL','2026-12-15'),('TSM','2026-12-15'),('BABA','2026-12-15')):
        w=np.searchsorted(wd,pd.Timestamp(dd)); r=np.arange(start[w],start[w+1]); j=[k for k in r if syms[z['i'][k]]==s]; print(s,wd[w].date(),'P/E %.1f'%(1/out['ep'][j[0]]) if j else 'not in the table')
if __name__=='__main__': main()
