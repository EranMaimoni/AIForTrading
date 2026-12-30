"""Protocol 24: the league on the past.  python league_rounds.py prep | run | show"""
import sys,pickle,numpy as np,pandas as pd,trader_rounds as R,trader_funds as U
from trader_rounds import T,P,d
from bot import league as G,company as C
from concurrent.futures import ProcessPoolExecutor
N0=U.N0; ID={k:N0+i for i,k in enumerate(U.F)}; ALL=('2019-07-01','2026-12-28')
def setup():
    g=pickle.load(open('../data/trader_funds.pkl','rb'))
    for k in('o','h','l','c'): P[k]=np.hstack([P[k][:,:N0],np.nan_to_num(g[k]).astype('float32')])
    P['valid']=np.hstack([P['valid'][:,:N0],np.isfinite(g['c'])]); R.HAIR=np.r_[R.HAIR[:N0],np.zeros(len(U.F))]; T.FUNDS={v:'' for v in ID.values()}; G.FUND_BOTS={k:(a,tuple(ID[z] for z in b),*c) for k,(a,b,*c) in G.FUND_BOTS.items()}; T.Sleeve=R.Sim
def play(names):
    setup(); X=pickle.load(open('../data/trader_x.pkl','rb')); E=pickle.load(open('../data/trader_fx.pkl','rb')); SP=pickle.load(open('../data/trader_spy.pkl','rb')); PT=pickle.load(open('../data/league_parts.pkl','rb')); bars=R.Bars(); b={k:v for k,v in G.new_books().items() if k in names}; i0,i1=d.searchsorted(pd.Timestamp(ALL[0])),d.searchsorted(pd.Timestamp(ALL[1]),side='right'); eq=[]; n={k:[] for k in b}; first=True; memo={}
    for t in range(i0-1,i1):
        if t>=i0:
            bar=bars.day(t); c={}; get=lambda q:c[q] if q in c else c.setdefault(q,bar(q))
            for k,v in b.items(): n[k]+=[z['return_pct'] for z in v.session(str(d[t].date()),get,{'overnight':SP[0][t],'intraday':SP[1][t]})]
            eq.append([v.equity for v in b.values()])
        if t+1<i1:
            x=pd.concat([X[t][0],E[t]]).astype({'above200':bool,'traded':bool,'top20':bool,'top60':bool}); p=PT.get(t)
            if first and p is None: p=next((PT[u] for u in range(t,t-8,-1) if u in PT),None)
            G.decide(b,x,p,str(d[t+1].date()),True,p is not None,t,memo=memo); first=False
    return pd.DataFrame(np.array(eq),index=d[i0:i1],columns=list(b)),{k:(len(v),np.mean(v) if v else 0,v) for k,v in n.items()}
if __name__=='__main__':
    if sys.argv[1]=='prep':
        I=np.load('../data/info.npz',allow_pickle=True); X9=I['X'][:,:9]; assert tuple(I['names'][:9])==C.SIGNALS,I['names'][:9]
        pickle.dump({R.ROWS[w]:pd.DataFrame(X9[R.start[w]:R.start[w+1]],index=R.WI[R.start[w]:R.start[w+1]],columns=C.SIGNALS) for w in R.full},open('../data/league_parts.pkl','wb')); S=np.load('../data/info_pred.npz')['S']; print('sum of the nine equals the old score',np.nanmax(np.abs(X9.sum(1)-S)))
    if sys.argv[1]=='run':
        names=list(G.new_books()); part=int(sys.argv[2]); mine=names[part::3]
        with ProcessPoolExecutor(4) as p: O=list(p.map(play,[mine[i::4] for i in range(4)]))
        pickle.dump((pd.concat([o[0] for o in O],axis=1),{k:v for o in O for k,v in o[1].items()}),open(f'../data/league_{part}.pkl','wb')); print('done',part)
    if sys.argv[1]=='show':
        from rounds import nw
        Q=[pickle.load(open(f'../data/league_{p}.pkl','rb')) for p in range(3)]; e=pd.concat([q[0] for q in Q],axis=1); n={k:v for q in Q for k,v in q[1].items()}; spy=pd.Series(R.spyline(ALL),e.index); L=np.log(pd.concat([pd.DataFrame(5e4,index=[e.index[0]-pd.Timedelta(days=1)],columns=e.columns),e])).diff().iloc[1:]; S=np.log(spy).diff().fillna(np.log(spy.iloc[0])); mine=G.strategies(e.columns); luck=[k for k in e if k not in mine]
        wk=lambda x:x.groupby(np.arange(len(x))//5).sum().values; c=lambda x:100*(np.exp(x.sum()*252/len(x))-1); A,B=slice('2019','2022'),slice('2023','2026')
        t=pd.DataFrame({k:[G.label(k),c(L[k]),c(L[k][A]),c(L[k][B]),100*(np.exp(L[k].cumsum())/np.exp(L[k].cumsum()).cummax()-1).min(),nw(wk(L[k]-S)),*n[k]] for k in e},index=['label','all','2019-22','2023-26','fall','t','trades','mean trade']).T
        for k in t.columns[1:]: t[k]=t[k].astype(float).round(2)
        print('SPY %.1f | %.1f | %.1f'%(c(S),c(S[A]),c(S[B]))); print(t.loc[mine].sort_values('all',ascending=False).drop(columns='label').to_string()); u=t.loc[luck,['all','2019-22','2023-26']]; print('random: median',u.median().to_dict(),'best',u.max().to_dict(),'95%',u.quantile(.95).round(1).to_dict()); print('strategies above SPY',[(int((t.loc[mine,k]>c(x)).sum()),int((t.loc[luck,k]>c(x)).sum())) for k,x in(('all',S),('2019-22',S[A]),('2023-26',S[B]))],'(ours, random)'); print('rank correlation of the two halves, ours %.2f random %.2f'%(t.loc[mine,'2019-22'].corr(t.loc[mine,'2023-26'],method='spearman'),t.loc[luck,'2019-22'].corr(t.loc[luck,'2023-26'],method='spearman')))
        print('the best 5 of 2019-22, afterwards:',t.loc[mine].nlargest(5,'2019-22')[['2019-22','2023-26']].to_dict('index'))
        M=L[mine]; av=np.log(np.exp(M).mean(axis=1)); q=pd.PeriodIndex(L.index,freq='Q'); qs=q.unique(); res={}; cor={}
        for back in(1,2,4,99):
            r=pd.Series(np.nan,L.index); cc=[]
            for j in range(4,len(qs)):
                h=(q<qs[j])&(q>=qs[max(0,j-back)]); s=M[h].sum(); top=s.nlargest(5).index; now=q==qs[j]; w=np.exp(M.loc[now,top].cumsum()).mean(axis=1); r[now]=np.log(w).diff().fillna(np.log(w.iloc[0])).values-10*.0; cc.append(s.corr(M[now].sum(),method='spearman'))
            res[back]=r; cor[back]=np.array(cc)
        for a,b,z in(('2020-07-01','2022-12-31','build'),('2023-01-01','2026-12-28','LOCKED')):
            print(z,'SPY %.1f, average of the 50 %.1f'%(c(S[a:b]),c(av[a:b])))
            for back,r in res.items(): x=r[a:b]; print(f'   best 5 of the last {back if back<99 else "all"} quarters: %.1f a year | minus average %+.1f t %.2f | minus SPY %+.1f t %.2f'%(c(x),5200*wk(x-av[a:b]).mean(),nw(wk(x-av[a:b])),5200*wk(x-S[a:b]).mean(),nw(wk(x-S[a:b]))))
        print('rank correlation, past to next quarter:',{k:'%.2f t %.1f'%(v.mean(),v.mean()/v.std(ddof=1)*len(v)**.5) for k,v in cor.items()})
