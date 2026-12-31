"""Protocol 29: buy at the open, or wait for the first hour to pass?  All moves are measured against SPY in the same hours."""
import pickle,numpy as np,pandas as pd,trader_rounds as R,trader_funds as U
B=pickle.load(open('../data/fh_bars.pkl','rb')); tr=pickle.load(open('../data/fh_trades.pkl','rb')); top=[str(s) for s in pickle.load(open('../data/fh_top.pkl','rb'))]; S=[str(s) for s in R.P['syms']]+U.F
H=['09:30','10:30','11:30','12:30','13:30','14:30','15:30']; T={'10:30':('open','10:30'),'12:30':('open','12:30'),'close':('close','15:30')}
def grid(f): return {h:pd.DataFrame({s:b[f][b.index.strftime('%H:%M')==h].pipe(lambda x:x.set_axis(x.index.strftime('%Y-%m-%d'))) for s,b in B.items()}).astype(float) for h in H}
O,C=grid('open'),grid('close'); C15=C['15:30']; op=O['09:30']; full=C15['SPY'].dropna().index; op=op.reindex(full)   # half days have no 15:30 bar and are left out
P={k:(O if f=='open' else C)[h].reindex(full) for k,(f,h) in T.items()}; rel=lambda k:100*np.log(P[k]/op).sub(np.log(P[k]['SPY']/op['SPY']),axis=0); raw=lambda k:100*np.log(P[k]/op)
M={k:rel(k) for k in T}; gap=100*np.log(op/C15.shift()); gap=gap.sub(gap['SPY'],axis=0)
def t(x,day):
    m=pd.Series(np.asarray(x,float)).groupby(np.asarray(day)).mean().dropna(); return m.mean()/(m.std()/len(m)**.5)
def show(name,x,day): x=pd.Series(np.asarray(x,float)); ok=x.notna().values; x,day=x[ok],np.asarray(day)[ok]; print(f'  {name:26}{x.mean():+.3f}%  t {t(x,day):+.2f}  median {x.median():+.3f}%  fell {100*(x<0).mean():.0f}%  n {len(x)}')
print('days',len(full),full[0],full[-1]); q=[(S[r['symbol']],r['entry'],r['book'],r['entry_price']) for r in tr]; mid=full[len(full)//2]
def at(m,s,e): return m.at[e,s] if s in m.columns and e in m.index else np.nan
Q=pd.DataFrame(q,columns=['s','e','book','px']); Q=Q[Q.e>=full[0]]; day=Q.e.values; print('1. the purchases of the bot',len(Q),'days',Q.e.nunique(),'| negative: waiting was cheaper')
for k in T:
    x=np.array([at(M[k],s,e) for s,e in zip(Q.s,Q.e)]); show('to '+k,x,day); a=Q.e.values<mid; print('     first half %+.3f (t %.2f)  second half %+.3f (t %.2f)'%(np.nanmean(x[a]),t(x[a],day[a]),np.nanmean(x[~a]),t(x[~a],day[~a])))
    show('  not against SPY',[at(raw(k),s,e) for s,e in zip(Q.s,Q.e)],day)
    if k=='10:30':
        for b in('short','medium','long'): m=(Q.book==b).values; show('  '+b,x[m],day[m])
print('2. the 500 most traded, every day'); c=[s for s in top if s in M['close'].columns]; g=gap[c]
for k in T:
    m=M[k][c]
    for n,z in(('all',g.notna()),('open more than 2% up',g>2),('open more than 2% down',g<-2),('the rest',g.abs()<=2)):
        v=m.where(z).mean(axis=1).dropna(); print(f'  to {k:6}{n:24}{v.mean():+.3f}%  t {v.mean()/(v.std()/len(v)**.5):+.2f}  days {len(v)}')
print('4. mean absolute move by hour',{h:round(float((100*np.log(C[h][c]/O[h][c])).abs().mean().mean()),2) for h in H})
# daily bars since 2019: the open against the close of the same day
d=R.d.strftime('%Y-%m-%d'); I={x:i for i,x in enumerate(d)}; G,*_=pickle.load(open('../data/trader_funds.pkl','rb')),0; N=U.N0; sp=pickle.load(open('../data/trader_spy.pkl','rb'))[1]; f=lambda k,i,j:R.P[k][i,j] if j<N else G[k][i,j-N]
x=[100*(np.log(f('c',I[r['entry']],r['symbol'])/f('o',I[r['entry']],r['symbol']))-np.log(sp[I[r['entry']]])) for r in tr]; e=np.array([r['entry'] for r in tr]); x=np.array(x)
print('3. daily bars, open to close'); show('since 2019',x,e); show('2019-2022',x[e<'2023'],e[e<'2023']); show('2023-2026',x[e>='2023'],e[e>='2023'])
z=[abs(f('c',I[r['entry']],r['symbol'])/f('o',I[r['entry']],r['symbol'])-C15.at[r['entry'],S[r['symbol']]]/op.at[r['entry'],S[r['symbol']]]) for r in tr if r['entry'] in full and S[r['symbol']] in C15.columns]; print('check, hourly against daily bars: median difference %.4f, over 2%%: %d of %d'%(np.nanmedian(z),np.sum(np.array(z)>.02),len(z)))
