"""Exploratory, after protocol 18: trend portfolio in futures plus the dual-listed trades on the free cash."""
import io,contextlib,numpy as np,pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import dual_rounds as m, lever_rounds as l
cal,half=m.cal,m.half; H=m.G[m.G.gap<-.005]; el=m.G.groupby('d').s.count(); N=H.groupby('d').s.transform('count')
def dual(w,c): return (w*(H.day-2*c)).groupby(H.d).sum().reindex(cal).fillna(0)
D={'careful: orders on all, 0.085%':dual(1/H.d.map(el),.00085),'middle: orders on all, 0.06%':dual(1/H.d.map(el),.0006),'good: sees the auction, 0.06%':dual(np.minimum(1/N,.25),.0006)}
t=l.V[('trend',.2)][0]['2015':]; s=l.s['2015':]
def show(n,r): c=(1+r).cumprod(); y=(1+r).groupby(r.index.year).prod()-1; print(f'{n:48}','%5.1f%% a year, worst fall %4.0f%%, after yearly tax %5.1f%%, years above 15%% %.0f of %d, losing years %d, sharpe %.2f'%(100*(c.iloc[-1]**(12/len(r))-1),100*(c/c.cummax().clip(lower=1)-1).min(),l.tax(r),(y>=.15).sum(),len(y),(y<0).sum(),(r-l.bill.reindex(r.index)).mean()/r.std()*12**.5))
print('2015-2026'); show('SPY',s); show('trend alone',t)
for k,d in D.items():
    q=((1+d).resample('ME').prod()-1).reindex(t.index).fillna(0); show('dual alone, '+k,q); show('  trend + 80% dual',t+.8*q); show('  SPY half in futures + 80% dual... SPY 1x + 0.8 dual',s+.8*q); print('   correlation with trend %.2f, with SPY %.2f'%(np.corrcoef(q,t)[0,1],np.corrcoef(q,s)[0,1]))
print('\nafter financing: all the money sits in shekels for the dual trades, so index exposure costs the bill rate + 0.5%'); f=l.bill.reindex(t.index)+.005/12; print('bill rate a year %.1f%%'%(1200*l.bill.reindex(t.index).mean()))
for k,d in D.items(): q=((1+d).resample('ME').prod()-1).reindex(t.index).fillna(0); show('SPY + 0.8 dual, '+k,s-f+.8*q); show('trend + 0.8 dual, '+k,t-l.bill.reindex(t.index)+.8*q)
