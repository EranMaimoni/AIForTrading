"""Protocol 18b: stocks, 10-year bonds and gold, equal risk, with or without a 10-month trend, levered to a target volatility."""
import sys,numpy as np,pandas as pd,requests,io; sys.path.insert(0,'/home/user/AIForTrading/swing_bot'); from bot.prices import fetch; from rounds import nw
from concurrent.futures import ThreadPoolExecutor
G,TR,TN,IR,GC=ThreadPoolExecutor(5).map(lambda s:fetch(s,'1962-01-01','2026-12-29').close.resample('ME').last(),['^GSPC','^SP500TR','^TNX','^IRX','GC=F'])
q=pd.read_csv(io.StringIO(requests.get('https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv',timeout=30).text),parse_dates=['Date']); q=q.set_index('Date').resample('ME').last(); dy=(q.Dividend/q.SP500).replace(0,np.nan).reindex(G.index).ffill()
st=(G.pct_change()+dy.shift()/12); t=TR.pct_change(); st=t.reindex(st.index).where(t.reindex(st.index).notna(),st); y=TN/100; n=10
def bond(y0,y1): c=y0/2; k=np.arange(1,21); T=(k/2)[None,:]-1/12; p=(c.values[:,None]/(1+y1.values[:,None]/2)**(2*T)).sum(1)+1/(1+y1.values/2)**(2*T[0,-1]); return pd.Series(p-1,index=y0.index)
bo=bond(y.shift(),y); g=pd.read_csv('../data/gold.csv'); g=pd.Series(g.Price.values,index=pd.to_datetime(g.Date)+pd.offsets.MonthEnd(0)).reindex(G.index); go=g.pct_change(); z=GC.pct_change().reindex(go.index); go=z.where(z.notna(),go); bill=(IR/100/12).shift(); X=pd.DataFrame(dict(stocks=st,bonds=bo,gold=go))['1970':]; bill=bill.reindex(X.index)
P=(1+X).cumprod(); on=(P>P.rolling(10).mean()).astype(float); iv=1/X.rolling(36).std(); base=iv.div(iv.sum(1),axis=0); cov=lambda w:pd.Series([np.sqrt(w.iloc[k]@X.iloc[max(0,k-35):k+1].cov()@w.iloc[k]*12) if k>=36 else np.nan for k in range(len(X))],index=X.index)
sb=cov(base)
def run(kind,vol):
    L=(vol/sb).clip(upper=3); w=base.mul(L,axis=0)*(on if kind=='trend' else 1); W=w.shift(); m=W.sum(1); r=(W*X).sum(1)+(1-m)*bill-(m-1).clip(lower=0)*.005/12-.0005*w.diff().abs().sum(1).shift(); return r['1973-02':],m['1973-02':]
def tax(r):
    v=1.;loss=0.;o=[]
    for _,h in r.groupby(r.index.year): e=v*(1+h).prod(); gain=e-v; use=min(loss,max(gain,0)); loss=loss-use+max(-gain,0); e-=.25*max(gain-use,0); o.append(e/v-1); v=e
    return 100*(v**(12/len(r))-1)
def show(r): c=(1+r).cumprod(); ye=(1+r).groupby(r.index.year).prod()-1; return '%5.1f%% / %4.0f%%, vol %4.1f, sharpe %.2f, after tax %4.1f, years>=15%%: %2.0f%%, losing years %2.0f%%, worst year %.0f%%'%(100*(c.iloc[-1]**(12/len(r))-1),100*(c/c.cummax().clip(lower=1)-1).min(),100*r.std()*12**.5,(r-bill.reindex(r.index)).mean()/r.std()*12**.5,tax(r),100*(ye>=.15).mean(),100*(ye<0).mean(),100*ye.min())
V={(k,v):run(k,v) for k in('static','trend') for v in(.12,.16,.20)}; A,B=slice('1973-02','1999-12'),slice('2000-01','2026-12')
for k,(r,m) in V.items(): print(k,'lev %.1f\n   build '%m.mean(),show(r[A]),'\n   locked',show(r[B]))
s=X.stocks['1973-02':]; print('SPY\n   build ',show(s[A]),'\n   locked',show(s[B]))
f=lambda r:(1+r).prod()**(12/len(r))-1; dd=lambda r:((1+r).cumprod()/(1+r).cumprod().cummax()-1).min(); good=[k for k,(r,_) in V.items() if dd(r[A])>-.4]; k=max(good,key=lambda k:f(V[k][0][A])); r=V[k][0][B]; lv=r.std()/s[B].std(); same=bill[B]+lv*(s[B]-bill[B])-max(lv-1,0)*.005/12; print('CHOSEN',k,'locked',show(r),'\nSPY at the same volatility',show(same),'\nminus SPY %.1f%% a year t %.2f, minus same-risk SPY %.1f t %.2f'%(1200*(np.log1p(r)-np.log1p(s[B])).mean(),nw(np.log1p(r)-np.log1p(s[B])),1200*(np.log1p(r)-np.log1p(same)).mean(),nw(np.log1p(r)-np.log1p(same))))
for a in('2000','2005','2010','2015','2020'): print(a,'+5y %.1f%%'%(100*f(r[a:str(int(a)+4)])),end=' | ')
print('2022: %.0f%%'%(100*((1+r['2022']).prod()-1))); print('checks: bond total return 1973+ %.1f%%, gold %.1f%%, stocks %.1f%%, bill %.1f%%'%tuple(100*f(x['1973-02':]) for x in(X.bonds,X.gold,X.stocks,bill)))
