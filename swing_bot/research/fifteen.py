"""Exploratory: how rare is 15% a year, and what did it take? Leverage pays the bill rate + 1% on the borrowed part and 0.9% a year in fees, reset daily."""
import index_timing as t,numpy as np,pandas as pd
r,b,p=t.r,t.bill,t.p; v=(1+r).cumprod()
for y in(1,5,10,15,20):
    n=252*y; x=((v.shift(-n)/v)**(1/y)-1).dropna(); print(f'S&P 500 since 1928, {y:2} years: {100*(x>=.15).mean():.1f}% of windows reached 15%, median {100*x.median():.1f}%, best {100*x.max():.1f}%, last {100*x.iloc[-1]:.1f}%, best window began {x.idxmax().date()}')
def lev(L): return L*r-(L-1)*(b+.01/252)-(.009/252 if L>1 else 0)
ab=(p>t.m200).astype(float).shift(2).fillna(0); mon=((p>t.m200).astype(float).where(t.end).ffill().fillna(0)).shift(2).fillna(0)
def show(n,x,per):
    print(f'{n:34}',' | '.join('%5.1f%% /%4.0f%%'%t.perf(x[a:z]) for a,z in per))
per=[('1960','2026'),('1960','1989'),('1990','2007'),('2000','2012'),('2008','2026')]; print('\n'+' '*34,[f'{a}-{z}' for a,z in per])
for L in(1,1.5,2,3): show(f'{L}x always',lev(L),per)
for L in(1.5,2,3):
    show(f'{L}x above 200, monthly',mon*lev(L)+(1-mon)*b-.0005*L*mon.diff().abs().fillna(0),per); show(f'{L}x above 200, daily',ab*lev(L)+(1-ab)*b-.0005*L*ab.diff().abs().fillna(0),per)
for L in(2,3):
    for n,m in(('monthly',mon),('daily',ab)): x=m*lev(L)+(1-m)*b-.0005*L*m.diff().abs().fillna(0); q=(1+x['1960':]).cumprod(); w=((q.shift(-5040)/q)**.05-1).dropna(); print(f'{L}x above 200, {n}: 20-year windows since 1960 at 15%+: {100*(w>=.15).mean():.0f}%, worst {100*w.min():.1f}%')
print()
for s in('SSO','UPRO','QQQ','QLD','BRK-A'):
    r2=__import__('json').load(__import__('urllib.request').request.urlopen(__import__('urllib.request').request.Request(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1=0&period2=1798700000&interval=1d',headers={'User-Agent':'Mozilla/5.0'}),timeout=30))['chart']['result'][0]; x=pd.Series(r2['indicators']['adjclose'][0]['adjclose'],index=pd.to_datetime(r2['timestamp'],unit='s').normalize(),dtype=float).dropna(); a=x.index[0]
    f=lambda x:(100*((x.iloc[-1]/x.iloc[0])**(365.25/(x.index[-1]-x.index[0]).days)-1),100*(x/x.cummax()-1).min()); print(s,a.date(),'%.1f%% / %.0f%%'%f(x),'S&P same time %.1f%% / %.0f%%'%f(v[a:]),'since 2006-07: %.1f%%'%f(x['2006-07':])[0])
m=lambda y,q=3000:q*(((1+y)**20-1)/((1+y)**(1/12)-1)); print([round(m(y)/1e6,2) for y in(.08,.10,.15)])
