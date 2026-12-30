"""Protocol 16: the measurable half of an analyst's work, five pillars and a fair value."""
import numpy as np,pandas as pd,slow_rounds as s,json
from slow_data import load,quarters,rank,mean
from rounds import nw
R0=.09; PAY=.35; END=.03
def fair(b,e1,e2,years):
    """value / price from book, two forecasts (all relative to the price) and the number of years the growth needs to fade"""
    b,e1,e2,years=[np.asarray(x,float) for x in(b,e1,e2,years)]; g0=np.where(e1>0,np.clip(e2/np.where(e1>0,e1,1)-1,-.10,.25),END); B=b.copy(); v=b.copy(); e=e1.copy(); ri=np.zeros_like(b)
    for t in range(1,16):
        if t==2: e=e2.copy()
        if t>2: g=END+(g0-END)*np.clip(1-(t-2)/years,0,1); e=e*(1+g)
        on=t<=np.maximum(years,2); r=np.where(on,e-R0*B,ri*.9); v=v+r/(1+R0)**t; ri=r; B=B+e*(1-PAY)
    return v+ri*.9/(1+R0-.9)/(1+R0)**15
def table():
    z=np.load('../data/info.npz',allow_pickle=True); X=z['X']; n=list(z['names']); D=s.D; d=s.d; syms=s.P['syms']; raw=s.P['raw']; C=s.C.values
    E=pd.read_parquet('../data/eps_estimate.parquet',columns=['date','act_symbol','period','consensus']); E=E[E.period.isin(['Current Year','Next Year'])]; E['date']=pd.to_datetime(E.date); E={a:g.pivot_table(index='act_symbol',columns='period',values='consensus',aggfunc='last') for a,g in E.groupby('date')}; ed=pd.DatetimeIndex(sorted(E))
    rd=lambda t,c:(lambda q:q[q.period=='Quarter'].drop(columns='period'))(pd.read_csv(f'../data/csv/{t}.csv',keep_default_na=False,na_values=[''],parse_dates=['date'],usecols=['act_symbol','date','period']+c)); sp=pd.read_csv('../data/all_splits.csv',keep_default_na=False); sp['ex']=pd.to_datetime(sp.ex_date.str[:10]); SP={k:[(e,a/b) for e,a,b in zip(h.ex,h.to_factor,h.for_factor) if a>0 and b>0 and a!=b] for k,h in sp.groupby('sym')}
    I,A,_=load(); q=quarters(I,A,SP)
    for t,c in(('balance_sheet_equity',['total_equity']),('balance_sheet_liabilities',['long_term_debt','current_portion_long_term_debt','notes_payable']),('balance_sheet_assets',['cash_and_equivalents'])): q=q.merge(rd(t,c).drop_duplicates(['act_symbol','date']),on=['act_symbol','date'],how='left')
    q=q.sort_values('avail'); si={x:k for k,x in enumerate(syms)}; COL={a:[si[x] for x in v if x in si] for a,v in json.load(open('../data/columns.json')).items()}; V=s.V; vp=np.full(len(D.i),np.nan); safe=vp.copy(); expect=vp.copy()
    for w in s.mo:
        r=np.arange(D.start[w],D.start[w+1]); i=D.i[r]; t=D.rows[w]; day=d[t]; k=ed.searchsorted(day)-1
        h=q[(q.avail<=day)&(q.date>=day-pd.Timedelta(days=230))].drop_duplicates('act_symbol',keep='last').copy(); col=lambda a:next((c for c in COL.get(a,()) if V[t,c]),-1); f=[]
        for a,e,dn in zip(h.act_symbol,h.date,h.done): L=[x for ex,x in SP.get(a,()) if e<ex<=day]; f.append(np.prod(L)/dn if L else 1/dn)
        h['sh']=h.average_shares*np.array(f); h['j']=[col(a) for a in h.act_symbol]; h=h[h.j>=0].drop_duplicates('j').set_index('j').reindex(i); cap=raw[t,i]*h.sh.values; cap=np.where(cap>1e7,cap,np.nan); b=np.clip(h.total_equity.values/cap,-.5,3); a=h.total_assets.values
        if day-ed[k]>pd.Timedelta(days=9): continue
        y=E[ed[k]]; y=y.assign(j=[col(x) for x in y.index]); y=y[y.j>=0].drop_duplicates('j').set_index('j').reindex(i); p=raw[t,i]; e1,e2=np.clip(y['Current Year'].values/p,-.5,.5),np.clip(y['Next Year'].values/p,-.5,.5); ql=pd.Series(s.Z['quality'][r]).rank(pct=True).values; yr=np.where(ql>2/3,15,np.where(ql>1/3,10,5)); vp[r]=fair(b,e1,e2,yr)
        vol=np.nanstd(np.diff(np.log(C[max(0,t-252):t+1][:,i]),axis=0),0); nd=(h[['long_term_debt','current_portion_long_term_debt','notes_payable']].sum(axis=1).values-h.cash_and_equivalents.values)/a; safe[r]=mean(rank(-nd),rank(-vol),s.Z['discipline'][r]); expect[r]=mean(*[rank(X[r,n.index(c)]) for c in('rev12','surprise','reaction')])
    return vp,safe,expect
if __name__=='__main__':
    D=s.D; vp,safe,expect=table(); f0=np.nan_to_num; q,g=s.Z['quality'],s.Z['growth']; val=np.full(len(vp),np.nan); P5=val.copy(); QV=val.copy(); qr=val.copy()
    for w in s.mo:
        r=np.arange(D.start[w],D.start[w+1]); val[r]=rank(vp[r]); qr[r]=rank(q[r]); gr=rank(g[r]); P5[r]=f0(qr[r])+f0(val[r])+f0(gr)+f0(rank(safe[r]))+f0(rank(expect[r])); QV[r]=np.where(np.isfinite(val[r])&np.isfinite(qr[r]),qr[r]+val[r],np.nan)
    G=np.where((vp>1)&(qr>0),P5,np.nan); np.savez('../data/analyst.npz',vp=vp,safe=safe,expect=expect,P5=P5); m=np.concatenate([np.arange(D.start[w],D.start[w+1]) for w in s.mo]); print('fair value known %.0f%%, median value/price %.2f, above the price %.0f%%, passes the gate %.0f%%'%(100*np.isfinite(vp[m]).mean(),np.nanmedian(vp[m]),100*(vp[m]>1).mean(),100*np.isfinite(G[m]).mean()))
    avg=s.base(); O={k:s.sim(x,s.mo) for k,x in dict(V=np.where(np.isfinite(vp),val,np.nan),QV=QV,P5=P5,G=G).items()}; lk,ls,le=[],[],[]
    for k in(2,3):
        v=max(O,key=lambda n:nw(s.diff(O[n][0],avg,s.ST[1][0],s.ST[k-1][1]))); e,x=s.diff(O[v][0],avg,*s.ST[k]),s.diff(O[v][0],s.SPY,*s.ST[k]); lk.append(e); ls.append(x); print(f'stage {k}: locked {v} %.1f/%.0f, average stock %.1f/%.0f, SPY %.1f/%.0f'%(*s.perf(O[v][0],*s.ST[k]),*s.perf(avg,*s.ST[k]),*s.perf(s.SPY,*s.ST[k])))
    e,x=np.concatenate(lk),np.concatenate(ls); print('VERDICT minus average %.1f t %.2f | minus SPY %.1f t %.2f'%(5200*e.mean(),nw(e),5200*x.mean(),nw(x))); T={}
    for k,x in {**{k:v[0] for k,v in O.items()},'average stock':avg,'SPY':s.SPY}.items(): e=s.diff(x,avg,s.A0,s.B0); y=s.diff(x,s.SPY,s.A0,s.B0); T[k]=[*['%.1f/%.0f'%s.perf(x,*s.ST[j]) for j in s.ST],*np.round(s.perf(x,s.A0,s.B0),1),round(5200*e.mean(),1),round(nw(e),2) if e.any() else 0,round(5200*y.mean(),1),round(nw(y),2) if y.any() else 0]
    print(pd.DataFrame(T,index=['7/19-21','22-23','24-26','a year','worst','-avg','t','-SPY','t SPY']).T.to_string()); w=s.mo[-1]; r=np.arange(D.start[w],D.start[w+1]); L=pd.DataFrame(dict(sym=s.P['syms'][D.i[r]],vp=vp[r],q=qr[r],P5=P5[r])); print(D.week_date[w].date(),L[L['sym'].isin(['NVDA','ORCL','COIN','MSFT','AAPL','GOOGL','META','AMZN','TSLA','PLTR','KO','JPM'])].round(2).to_string(index=False)); print(L[(L.vp>1)&(L.q>0)].sort_values('P5',ascending=False).head(15).round(2).to_string(index=False))
