"""Protocol 15, the table: every small company at the start of every quarter, what was known then, and what became of it."""
import numpy as np,pandas as pd,json,hashlib
from slow_data import load,quarters
H=750
def build():
    P=np.load('../data/panel_info.npz',allow_pickle=True); syms=list(P['syms']); d=pd.DatetimeIndex(P['dates']); V=P['valid']; c=np.where(V,P['c'],np.nan); c[c<=0]=np.nan; raw=P['raw']; dv=np.where(V,P['dv'],np.nan); hair=P['hair']; T,N=c.shape
    C=pd.DataFrame(c).ffill().values; J=C[1:]/C[:-1]; J=np.where(J>=4.75,J,1.); J=np.vstack([J,np.ones((1,N))]); C=C*np.cumprod(J[::-1],0)[::-1]; last=np.where(V.any(0),T-1-np.argmax(V[::-1],0),-1); first=np.argmax(V,0)
    sp=pd.read_csv('../data/all_splits.csv',keep_default_na=False); sp['ex']=pd.to_datetime(sp.ex_date.str[:10]); SP={s:[(e,a/b) for e,a,b in zip(h.ex,h.to_factor,h.for_factor) if a>0 and b>0 and a!=b] for s,h in sp.groupby('sym')}
    I,B,_=load(); q=quarters(I,B,SP); q['margin']=q.op4/q.sales4.where(q.sales4>0); g=q.groupby('act_symbol'); year=(q.date-g.date.shift(4)).dt.days.between(350,380); q['margin_y']=g.margin.shift(4).where(year); q['gs']=q.sales4/q.sales4_y.where(q.sales4_y>1)-1; q['gs_y']=q.groupby('act_symbol').gs.shift(2)
    R=lambda t,x:pd.read_csv(f'../data/csv/{t}.csv',keep_default_na=False,na_values=[''],parse_dates=['date'],usecols=['act_symbol','date','period']+x)
    for t,x in(('balance_sheet_equity',['total_equity']),('balance_sheet_liabilities',['long_term_debt','current_portion_long_term_debt','notes_payable']),('balance_sheet_assets',['cash_and_equivalents'])): y=R(t,x); q=q.merge(y[y.period=='Quarter'].drop(columns='period').drop_duplicates(['act_symbol','date']),on=['act_symbol','date'],how='left')
    q=q.sort_values('avail'); cf=R('cash_flow_statement',['net_cash_from_operating_activities','property_and_equipment']); cf=cf[cf.period=='Year']; cf['avail']=cf.date+pd.Timedelta(days=105); cf=cf.sort_values('avail')
    ix={s:k for k,s in enumerate(syms)}; COL={s:[ix[x] for x in v if x in ix] for s,v in json.load(open('../data/columns.json')).items()}
    days=[d.searchsorted(pd.Timestamp(year=y,month=m,day=1)) for y in range(2018,2027) for m in(1,4,7,10) if pd.Timestamp('2018-07-01')<=pd.Timestamp(year=y,month=m,day=1)]+[T-1]; out=[]
    for t in days:
        day=d[t]; v=V[t]; md=np.nanmedian(dv[max(0,t-62):t+1],0)
        h=q[(q.avail<=day)&(q.date>=day-pd.Timedelta(days=230))].drop_duplicates('act_symbol',keep='last').copy(); y=cf[(cf.avail<=day)&(cf.date>=day-pd.Timedelta(days=500))].drop_duplicates('act_symbol',keep='last').set_index('act_symbol')
        h['j']=[next((k for k in COL.get(s,()) if v[k]),-1) for s in h.act_symbol]; h=h[h.j>=0].drop_duplicates('j'); f=[]
        for s,e,dn in zip(h.act_symbol,h.date,h.done): L=[k for ex,k in SP.get(s,()) if e<ex<=day]; f.append((np.prod(L)/dn if L else 1/dn) if dn!=1 else (np.prod(L) if L else 1.))
        h['shares']=h.average_shares*np.array(f); j=h.j.values; cap=raw[t,j]*h.shares.values; ok=(cap>=5e7)&(cap<=2e9)&(raw[t,j]>=1)&(md[j]>=3e5)&(h.total_assets.values>0); h=h[ok]; j=j[ok]; cap=cap[ok]; y=y.reindex(h.act_symbol); a=h.total_assets.values; x=C[max(0,t-252):t+1][:,j]; p=x[-1]; n=len(x)
        r1=pd.DataFrame(x[-64:]).pct_change(fill_method=None); vol=dv[max(0,t-130):t+1][:,j]; back=lambda k:np.where(first[j]<=t-k,p/x[max(0,n-1-k)],np.nan); sb=np.array([np.prod([k for ex,k in SP.get(s,()) if e-pd.Timedelta(days=365)<ex<=e]) for s,e in zip(h.act_symbol,h.date)]); gsh=h.average_shares.values/(h.average_shares_y.values*sb)
        F=dict(size=np.log(cap),fcf=(y.net_cash_from_operating_activities+y.property_and_equipment).values/cap,sp=h.sales4.values/cap,bp=h.total_equity.values/cap,op=h.op4.values/a,gp=h.gross_profit4.values/a,growth=h.gs.values,accel=(h.gs-h.gs_y).values,margin=(h.margin-h.margin_y).values,dilution=np.where((gsh>.2)&(gsh<20),gsh,np.nan),assets=a/h.total_assets_y.values-1,cash=h.cash_and_equivalents.values/a,debt=h[['long_term_debt','current_portion_long_term_debt','notes_payable']].sum(axis=1).values/a,mom12=np.where(first[j]<=t-252,x[-22]/x[0],np.nan) if n>252 else np.full(len(j),np.nan),mom6=back(126),high=p/np.nanmax(x,0),low=p/np.nanmin(x,0),ma200=p/np.nanmean(x[-200:],0),volume=np.nanmean(vol[-10:],0)/np.nanmedian(vol[:-10],0),vola=r1.std().values,age=np.minimum(t-first[j],504).astype(float))
        e=min(T-1,t+1+H); b=t+1
        if t+1+H<T:
            z=np.minimum(last[j],e); dead=last[j]<e; m=np.where(last[j]>=b,C[z,j]/C[b,j],np.nan)*np.where(dead,1-hair[j],1); peak=np.array([np.nanmax(C[b:zz+1,k])/C[b,k] if zz>=b else np.nan for k,zz in zip(j,z)]); low=np.array([np.nanmin(C[b:zz+1,k])/C[b,k] if zz>=b else np.nan for k,zz in zip(j,z)])
        else: m=peak=low=np.full(len(j),np.nan); dead=np.zeros(len(j),bool)
        out.append(pd.DataFrame(dict(day=day,t=t,j=j,sym=h.act_symbol.values,cap=cap,price=raw[t,j],mdv=md[j],sales=h.sales4.values,mult=m,peak=peak,trough=low,dead=dead,growth_raw=h.gs.values,op_raw=h.op4.values,**{'f_'+k:u for k,u in F.items()})))
    f=pd.concat(out,ignore_index=True).replace([np.inf,-np.inf],np.nan); f['half']=[int(hashlib.md5(s.encode()).hexdigest(),16)%2 for s in f.sym]; f.to_pickle('../data/small.pkl'); return f,C,raw,V,d,syms
if __name__=='__main__':
    f,C,raw,V,d,syms=build(); g=f[f.mult.notna()]; print(len(f),'rows',f.day.nunique(),'dates',g.day.nunique(),'with an outcome'); print(f.groupby('day').size().to_dict()); print('5x %.2f%% 10x %.2f%% halved %.0f%% median %.2f mean %.2f'%(100*(g.mult>=5).mean(),100*(g.mult>=10).mean(),100*(g.mult<=.5).mean(),g.mult.median(),g.mult.mean())); print(f.filter(like='f_').notna().mean().round(2).to_dict())
    # suspicious one-day jumps inside the winners: a missed reverse split looks like a miracle
    w=g[g.mult>=5].drop_duplicates('sym',keep='first'); L=[]
    for s,j,t in zip(w.sym,w.j,w.t):
        x=C[t+1:t+752,j]; r=x[1:]/x[:-1]; k=int(np.nanargmax(r)); 
        if r[k]>1.8: L.append((s,str(d[t+2+k].date()),round(float(r[k]),2),round(float(raw[t+1+k,j]),2),round(float(raw[t+2+k,j]),2)))
    print(len(w),'different winners; one-day jumps above 80%:',len(L)); print(L)
