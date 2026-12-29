"""One combination, decided before looking: half the rank of the dynamic price score, half the rank of the information average."""
import numpy as np,pandas as pd,info_rounds as I
import info_compare as K
from info_bot import D,P,bot,spy,run,stats,H
from rounds import cohorts,buffered,nw,top
cs=lambda x:(pd.Series(x).groupby(D.w).rank(pct=True)-.5).values
dyn=K.S[D.rows[D.w],D.i].astype(float); live=np.isfinite(P['S']); print('stocks of the information universe that the dynamic one also scores: %.0f%%'%(100*np.isfinite(dyn[live]).mean())); a,b=cs(P['S']),cs(np.where(live,dyn,np.nan)); P['X']=np.where(np.isfinite(a)&np.isfinite(b),a+b,np.nan); P['Y']=np.where(np.isfinite(b),dyn,np.nan); print('correlation of the two scores %.2f'%pd.Series(a).corr(pd.Series(b)))
if __name__=='__main__':
    base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False); d=D.week_date; rows=[]
    for n,t in (('S','information'),('Y','dynamic prices'),('X','both')):
        for s,r in (('4 weeks',cohorts(D,lambda w:top(D,P[n],w) if np.isfinite(P[n][D.start[w]:D.start[w+1]]).any() else None,True)),('until out of 200',buffered(D,P[n])[0])):
            e=r-base; rows.append((t,s,*[round(5200*np.nanmean(e[(d>=u)&(d<=v)]),1) for u,v in I.STAGES.values()],round(5200*np.nanmean(e[d>='2019-07-01']),1),round(nw(e[d>='2019-07-01']),2)))
    print('top 50, net excess over the average stock\n',pd.DataFrame(rows,columns=['score','held','stage1','stage2','stage3','all','t']).to_string(index=False))
    rnd=np.array([100*(run(None,*h,n=200)[0][:,-1].mean()/1e4-1) for h in H]); s=np.array([100*(spy[u:v].iloc[-1]/spy[:u].iloc[-1]-1) for u,v in H]); rows=[]
    for n,t in (('S','information'),('Y','dynamic prices'),('X','both')):
        for tag,kw in {'60 sessions':dict(keep=0),'until out of 200':dict(maxd=9999),'both rules':{}}.items():
            e=run(P[n],'2019-07-01','2026-12-28',**kw); c=stats(e[0][0]); g=[round(stats(run(P[n],u,v,**kw)[0][0])[0],1) for u,v in I.STAGES.values()]; h=np.array([100*(run(P[n],*u,**kw)[0][0,-1]/1e4-1) for u in H]); x,y=h-rnd,h-s; rows.append((t,tag,round(c[0],1),round(c[1]),*g,round(2*x.mean(),1),round(x.mean()/x.std(ddof=1)*15**.5,1),int((x>0).sum()),round(2*y.mean(),1),round(y.mean()/y.std(ddof=1)*15**.5,1),int((y>0).sum())))
    print('\nbot: 15 positions, stop and target\n',pd.DataFrame(rows,columns=['score','exit','CAGR','maxDD','stage1','stage2','stage3','-random/yr','t','wins','-SPY/yr','t ','wins ']).to_string(index=False)); print('SPY 14.7 / -34; stages 22.8, 1.3, 17.6')
