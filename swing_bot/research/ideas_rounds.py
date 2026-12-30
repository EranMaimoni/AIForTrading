"""Protocol 25: the twenty new ideas on the past.  python ideas_rounds.py prep | run | show"""
import sys,json,pickle,numpy as np,pandas as pd,trader_rounds as R,league_rounds as LR
from trader_rounds import T,P,d
from bot import league as G,ideas as N
from concurrent.futures import ProcessPoolExecutor
ALL=LR.ALL; syms=list(map(str,P['syms'])); si={s:k for k,s in enumerate(syms)}; V=P['valid']; TUE=R.wrow; i0=d.searchsorted(pd.Timestamp(ALL[0])); DAYS=sorted({i0-1,*[int(t) for t in TUE if t>=i0-1]})
def frames():
    F=pickle.load(open('../data/ideas_funds.pkl','rb')); g=lambda c:pd.DataFrame({k:b[c]*(b.factor if c!='dollar_volume' else 1) for k,b in F.items() if k not in('BIL','^VIX3M')}).reindex(d); return {k:g(k) for k in('open','high','low','close','dollar_volume')}
def newcolumn(t):   # a renamed stock is not a new one: another column ended just before at nearly the same price
    first=V.argmax(0); y=np.flatnonzero((first>t-250)&(first<=t-59)&V[t]); return y
def prep(ts):
    COL={s:[si[x] for x in v if x in si] for s,v in json.load(open('../data/columns.json')).items()}; dv=pd.concat([pd.read_csv('../data/full_dividends.csv',keep_default_na=False),pd.read_csv('../data/dead_dividend.csv',keep_default_na=False).set_axis(['sym','ex_date','amount'],axis=1)]).drop_duplicates(['sym','ex_date']); dv['r']=d.searchsorted(pd.to_datetime(dv.ex_date.str[:10])); dv=dv[(dv.r>0)&(dv.r<len(d))]; sp=pd.read_csv('../data/all_splits.csv',keep_default_na=False); sp['r']=d.searchsorted(pd.to_datetime(sp.ex_date.str[:10])); sp=sp[(sp.r>0)&(sp.r<len(d))]
    D=np.zeros(V.shape,'float32'); S=np.ones(V.shape,'float32')
    for s,r,a in zip(dv.sym,dv.r,dv.amount.astype(float)):
        for k in COL.get(s,()):
            if V[r,k]: D[r,k]=a
    for s,r in zip(sp['sym'],sp.r):
        for k in COL.get(s,()): S[r,k]=2
    q=pd.read_csv('../data/csv/income_statement.csv',keep_default_na=False,na_values=[''],parse_dates=['date'],usecols=['act_symbol','date','period','average_shares','net_income','sales']).rename(columns={'act_symbol':'symbol','average_shares':'shares','net_income':'income'}); q=q[q.date>='2016-06-01']; first=V.argmax(0); last=len(d)-1-V[::-1].argmax(0); lastc={k:P['c'][last[k],k] for k in range(len(syms))}; X=pickle.load(open('../data/trader_x.pkl','rb')); out={}
    for t in ts:
        x=X[t][0]; i=np.array(x.index); w=slice(t-252,t+1); f=lambda A,m=True:pd.DataFrame(np.where(V[w][:,i],A[w][:,i],np.nan) if m else A[w][:,i],columns=i); m=N.measure(f(P['o']),f(P['c']),f(D,0),f(S,0)); m['paid']*=(x.price/x.raw).reindex(m.index)
        z=N.statements(q[(q.date<=d[t])&(q.date>=d[t]-pd.Timedelta(days=960))],d[t]); at={}; I=set(i.tolist())
        for s in z.index:
            c=[k for k in COL.get(s,()) if k in I]
            if c: at[s]=max(c,key=lambda k:V[max(0,t-62):t+1,k].sum())
        z=z[z.index.isin(list(at))]; z.index=[at[s] for s in z.index]; z=z[~z.index.duplicated()]
        y=np.flatnonzero((first>max(t-250,5))&(first<=t-59)&V[t]); y=np.array([k for k in y if P['raw'][t,k]>=5 and not any(abs(np.log(lastc[j]/P['c'][first[k],k]))<.05 for j in np.flatnonzero((last<first[k])&(last>=first[k]-3)))],int); g=lambda A:pd.DataFrame(np.where(V[w][:,y],A[w][:,y],np.nan),columns=y); u=T.measure(g(P['c']),g(P['h']),g(P['l']),g(P['dv'])) if len(y) else x.head(0); u=u[u.traded&(u.atr>0)&u.bars.between(60,249)&(u.money>=x.money.nlargest(1000).min())]; out[t]=dict(stocks=m.astype({'due':bool}),statements=z,young=u)
    return out
class Bars(R.Bars):
    def __init__(s): super().__init__(); s.g=frames(); s.a={k:{c:s.g[c][k].values for c in('open','high','low','close')} for k in N.FUNDS}
    def day(s,t):
        f=super().day(t)
        def bar(k):
            if not isinstance(k,str): return f(k)
            z={c:float(v[t]) for c,v in s.a[k].items()}; return z|{'split':1.,'dividend':0.} if np.isfinite(z['close']) else None
        return bar
def play(names):
    T.Sleeve=R.Sim; X=pickle.load(open('../data/trader_x.pkl','rb')); SP=pickle.load(open('../data/trader_spy.pkl','rb')); M=pickle.load(open('../data/ideas_prep.pkl','rb')); PT=pickle.load(open('../data/league_parts.pkl','rb')); bars=Bars(); g=bars.g; b={k:v for k,v in G.new_books().items() if k in names}; i1=d.searchsorted(pd.Timestamp(ALL[1]),side='right'); eq=[]; tr=[]; memo={}
    F=pickle.load(open('../data/ideas_funds.pkl','rb')); C=pd.DataFrame({k:F[k].close*F[k].factor for k in list(N.FUNDS)+['^VIX']}).reindex(F['IEF'].index); C['SPY']=pd.Series(np.cumprod(np.nan_to_num(SP[0]*SP[1],nan=1.)),d).reindex(C.index); off=C.index.get_indexer(d); assert (off>=0).all(); cc=pd.DataFrame(np.where(V,P['c'],np.nan),index=d); me=cc.groupby(d.to_period('M')).last(); mr=me.pct_change(fill_method=None)
    for t in range(i0-1,i1):
        if t>=i0:
            bar=bars.day(t); c={}; get=lambda q:c[q] if q in c else c.setdefault(q,bar(q))
            for v in b.values(): tr+=v.session(str(d[t].date()),get,{'overnight':SP[0][t],'intraday':SP[1][t]})
            eq.append([v.equity for v in b.values()])
        if t+1<i1:
            e=d[t+1]; x=X[t][0].astype({'above200':bool,'traded':bool,'top20':bool,'top60':bool}); w=slice(t-252,t+1); h=lambda k:g[k].iloc[w][list(N.FUNDS)]; more={'closes':C.iloc[off[t]-800:off[t]+1],'funds':T.measure(h('close'),h('high'),h('low'),h('dollar_volume')),'season':None}|M.get(t,{})
            if e.day<=10 and memo.get('season')!=str(e)[:7] and 'season' in b:
                s=N.same_month(mr.loc[:e.to_period('M')-1,list(x.money.nlargest(500).index)],e.to_period('M')).dropna(); more['season']=s if len(s)>200 else None
            p=PT.get(t); p=p if p is not None or t!=i0-1 else next((PT[u] for u in range(t,t-8,-1) if u in PT),None); G.decide(b,x,p,str(e.date()),True,t in M,t,'',more,memo)
    return pd.DataFrame(np.array(eq),index=d[i0:i1],columns=list(b)),tr
if __name__=='__main__':
    if sys.argv[1]=='prep':
        a,b=int(sys.argv[2]),int(sys.argv[3])
        with ProcessPoolExecutor(4) as p: O=[o for o in p.map(prep,np.array_split(DAYS[a:b],4))]
        pickle.dump({k:v for o in O for k,v in o.items()},open(f'../data/ideas_prep_{a}.pkl','wb')); print('weeks',sum(map(len,O)))
    if sys.argv[1]=='run':
        n=list(N.PLANS)+list(N.SCORES)
        with ProcessPoolExecutor(4) as p: O=list(p.map(play,[n[i::4] for i in range(4)]))
        pickle.dump((pd.concat([o[0] for o in O],axis=1)[n],[q for o in O for q in o[1]]),open('../data/ideas_out.pkl','wb'))
    if sys.argv[1] in('run','show'):
        from rounds import nw
        e,tr=pickle.load(open('../data/ideas_out.pkl','rb')); tr=pd.DataFrame(tr); spy=pd.Series(R.spyline(ALL),e.index); lg=lambda s:np.log(s).diff().fillna(np.log(s.iloc[0])); L=lg(e/5e4); S=lg(spy); c=lambda x:100*(np.exp(x.sum()*252/len(x))-1); wk=lambda x:x.groupby(np.arange(len(x))//5).sum().values; A,B=slice('2019','2022'),slice('2023','2026'); print('SPY %.1f | %.1f | %.1f'%(c(S),c(S[A]),c(S[B]))); rows={}
        for k in e: q=tr[tr.book==k]; v=np.exp(L[k].cumsum()); rows[k]=dict(all=c(L[k]),a=c(L[k][A]),b=c(L[k][B]),fall=100*(v/v.cummax()-1).min(),t=nw(wk(L[k]-S)),trades=len(q),mean=q.return_pct.mean(),win=100*(q.return_pct>0).mean(),days=q.sessions.mean())
        print(pd.DataFrame(rows).T.sort_values('all',ascending=False).round(2).to_string())
