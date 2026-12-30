"""Protocol 14: a broad index at the right time, by moving averages and by valuation."""
import json,urllib.request,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
def get(s):
    r=json.load(urllib.request.urlopen(urllib.request.Request(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1=-2208988800&period2=1798700000&interval=1d',headers={'User-Agent':'Mozilla/5.0'}),timeout=30))['chart']['result'][0]
    x=pd.Series(r['indicators']['quote'][0]['close'],index=(pd.to_datetime(r['timestamp'],unit='s')+pd.Timedelta(seconds=r['meta']['gmtoffset'])).normalize(),dtype=float).dropna(); return x[~x.index.duplicated(keep='last')]
S={'S&P 500':'%5EGSPC','bill':'%5EIRX','TR':'%5ESP500TR','Nasdaq 100':'%5ENDX','Nikkei':'%5EN225','DAX':'%5EGDAXI','FTSE 100':'%5EFTSE','TA-125':'%5ETA125.TA','World dev. ex US':'EFA','Emerging':'EEM'}
P=dict(zip(S,ThreadPoolExecutor(5).map(get,S.values())))
sh=pd.read_csv('../shiller.csv',parse_dates=['Date']).set_index('Date'); FEE=.0005
def lag(x): return x.shift(1).fillna(0)          # decided at a close
def perf(r): v=(1+r).cumprod(); return 100*(v.iloc[-1]**(252/len(r))-1),100*(v/v.cummax()-1).min()
def nw(x,k=6):
    e=(x-x.mean()).values; v=(e@e+2*sum((1-j/(k+1))*(e[j:]@e[:-j]) for j in range(1,k+1)))/len(e)**2; return x.mean()/v**.5
def run(w,r,c):                                   # weight decided at yesterday's close is traded at today's close, so it earns from tomorrow
    w=w.shift(2).fillna(0) if not isinstance(w,float) else pd.Series(w,index=r.index); return w*r+(1-w)*c-FEE*w.diff().abs().fillna(0),w
def taxed(w,r,c,rate=.25):
    """25% on realised gains and on interest, losses carried forward, everything sold at the end"""
    v=1.; hold=0.; basis=0.; cash=1.; loss=0.; W=w.values; R=r.values; C=c.values; prev=0.
    for t in range(len(W)):
        if abs(W[t]-prev)>1e-9:
            tot=hold+cash; d=W[t]*tot-hold
            if d<0: q=-d/hold; g=q*(hold-basis); basis*=1-q; hold+=d; use=min(max(g,0),loss); loss-=use; loss+=max(-g,0); cash+=-d*(1-FEE)-rate*max(g-use,0)
            else: d=min(d,cash); hold+=d*(1-FEE); basis+=d; cash-=d
            prev=W[t]
        hold*=1+R[t]; i=cash*C[t]; cash+=i*(1-rate)
    g=hold-basis-loss; return 100*((hold+cash-rate*max(g,0))**(252/len(W))-1)
p=P['S&P 500']; m=p.index.to_period('M'); dy=(sh.Dividend.ffill()/sh.SP500); dy.index=dy.index.to_period('M'); r=p.pct_change().fillna(0)+dy.shift(1).reindex(m).ffill().values/252
bill=(P['bill'].reindex(p.index).ffill()/100/252).fillna(0); m50,m200=p.rolling(50).mean(),p.rolling(200).mean()
cape=sh.PE10.dropna(); med=cape.expanding(120).median(); cape.index=med.index=cape.index.to_period('M'); K=pd.Series(cape.shift(1).reindex(m).ffill().values,p.index); M=pd.Series(med.shift(1).reindex(m).ffill().values,p.index); rich=K>M
end=pd.Series(m!=np.r_[m[1:],m[-1:]+1],p.index); above=(p>m200).astype(float)
RULE={'hold':1.,'above 200, daily':above,'above 200, monthly':above.where(end).ffill().fillna(0),'50 above 200':(m50>m200).astype(float),'above 50':(p>m50).astype(float),'half when CAPE rich':1-.5*rich,'cash if rich and below 200':1-(rich&(p<m200)).astype(float)}
def table(a,b,tax=False):
    k=(p.index>=a)&(p.index<=b); out={}; h=run(1.,r,bill)[0][k]; hm=(1+h).resample('ME').prod()
    for n,w in RULE.items():
        x,ww=run(w,r,bill); x,ww=x[k],ww[k]; y,dd=perf(x); d=(1+x).resample('ME').prod()-hm; out[n]=[round(y,1),round(dd),0 if n=='hold' else round(nw(d),2),f'{100*ww.mean():.0f}%',round(ww.diff().abs().sum()/(len(ww)/252),1),round((x-bill[k]).mean()/x.std()*252**.5,2)]+([round(taxed(ww,r[k],bill[k]),1)] if tax else [])
    return pd.DataFrame(out,index=['% a year','worst fall','t vs hold','in market','trades a year','Sharpe']+(['after 25% tax'] if tax else [])).T
def deposits(a,b):
    """one unit in the first session of every month; what waits earns the bill rate; nothing is ever sold"""
    k=np.flatnonzero((p.index>=a)&(p.index<=b)); peak=p.cummax(); G={'at once':pd.Series(True,p.index),'wait: below 200':p<m200,'wait: above 200':p>m200,'wait: 50 above 200':m50>m200,'wait: 10% off the peak':p<=.9*peak,'wait: CAPE below median':~rich}; R,C=r.values,bill.values; first=np.r_[True,m[1:]!=m[:-1]]; out={}
    for n,g in G.items():
        g=g.values; s=c=0.; idle=[]; inn=0
        for t in k:
            s*=1+R[t]; c*=1+C[t]
            if first[t]: c+=1; inn+=1
            if c>0 and g[t-1]: s+=c*(1-FEE); c=0.
            idle.append(c/(s+c) if s+c else 0)
        out[n]=[round(s+c,1),f'{100*np.mean(idle):.0f}%']
    f=pd.DataFrame(out,index=['final','waiting cash']).T; f['vs at once']=[f'{100*(x/f.final.iloc[0]-1):+.1f}%' for x in f.final]; return f,inn
if __name__=='__main__':
    q=P['TR']; print('check against the official total return index, yearly: %.2f / %.2f'%(perf(r[q.index[1]:])[0],perf(q.pct_change().dropna())[0]))
    for a,b in(('1960','2026-12-31'),('1960','1989-12-31'),('1990','2007-12-31'),('2008','2026-12-31'),('1929','1959-12-31')): print(f'\n{a}-{b[:4]}'+(' (cash earns nothing before 1960)' if a=='1929' else '')+'\n'+table(a,b,b[:4]=='2026').to_string())
    for a,b in(('1960','2026-12-31'),('1960','1989-12-31'),('1990','2007-12-31'),('2008','2026-12-31')): f,n=deposits(a,b); print(f'\ndeposits {a}-{b[:4]}, {n} units\n'+f.to_string())
    print('\nother markets, price only, no interest on cash')
    for n in('Nasdaq 100','Nikkei','DAX','FTSE 100','TA-125','World dev. ex US','Emerging'):
        x=P[n]; rr=x.pct_change().fillna(0); z=rr*0; a,b=x.rolling(50).mean(),x.rolling(200).mean(); k=slice(202,None); L=[]
        for w in(1.,(x>b).astype(float),(a>b).astype(float),(x>a).astype(float)): y=run(w,rr,z)[0].iloc[k]; L.append('%5.1f/%4.0f'%perf(y))
        print(f'{n:18}{x.index[202].year}  hold {L[0]} | above 200 {L[1]} | 50 above 200 {L[2]} | above 50 {L[3]}')
    print('\nnow'); 
    for n in('S&P 500','Nasdaq 100','World dev. ex US','Emerging','TA-125'): x=P[n]; a,b=x.rolling(50).mean().iloc[-1],x.rolling(200).mean().iloc[-1]; print(f'{n:18}{x.index[-1].date()} {x.iloc[-1]:9.1f}  vs 50: {100*(x.iloc[-1]/a-1):+.1f}%  vs 200: {100*(x.iloc[-1]/b-1):+.1f}%  50 vs 200: {100*(a/b-1):+.1f}%  off peak {100*(x.iloc[-1]/x.max()-1):+.1f}%')
    print('CAPE',cape.iloc[-1],'median',round(med.iloc[-1],1),'higher in %.1f%% of months'%(100*(cape>cape.iloc[-1]).mean()))
    f=(1+r).cumprod(); y10=(f.shift(-2520)/f)**.1-1; g=pd.DataFrame(dict(c=K,y=y10))['1960':].dropna(); print((100*g.groupby(pd.cut(g.c,[0,12,16,20,25,30,99])).y.agg(['mean','min','max','size'])).round(1).to_string())
