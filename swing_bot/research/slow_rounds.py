"""Eighth protocol: financial statements and long trends, decided monthly or weekly, 30 stocks held until they leave the best 150."""
import numpy as np,pandas as pd,info_rounds as I
from rounds import nw
D=I.Info(); P=np.load('../data/panel_info.npz',allow_pickle=True); V=P['valid']; C=pd.DataFrame(np.where(V,P['c'],np.nan)).ffill(); RET=C.pct_change(fill_method=None).replace([np.inf,-np.inf],0).fillna(0).values;   # one listing (DEC, 2023-11-30) starts from a price of zero
LAST=np.where(V.any(0),len(V)-1-np.argmax(V[::-1],0),-1); hair=P['hair']; Z=np.load('../data/slow.npz'); d=D.dates; SPY=pd.Series(D.spy).pct_change().fillna(0).values; ST=I.STAGES; A0,B0='2019-07-01','2026-12-31'
F,T,A,up=Z['F'],Z['T'],Z['A'],Z['up']; f0=lambda x:np.nan_to_num(x)
SC={'F':F,'T':T,'FT':f0(F)+f0(T),'FU':np.where(up,f0(F),-9),'FA':f0(F)+f0(A),'FTA':f0(F)+f0(T)+f0(A)}
wk=np.flatnonzero((D.week_date>='2019-06-20')&(np.diff(D.start)>=900));   # two weeks hold 22 and 2 stocks because of missing data: the week before stays in force
per=D.week_date[wk].to_period('M'); mo=wk[np.r_[True,per[1:]!=per[:-1]]]
def sim(p,weeks,k=30,keep=150):
    """equal weights set again at each decision, traded at the next close; a dead stock is sold at its last price less the haircut"""
    r=np.zeros(len(d)); held=np.zeros(0,int); w0=np.zeros(D.N); log=[]; born={}; ages=[]
    for q,w in enumerate(weeks):
        s=np.arange(D.start[w],D.start[w+1]); o=s[np.argsort(-np.nan_to_num(p[s],nan=-9),kind='stable')]; o=o[np.nan_to_num(p[o],nan=-9)>-9]; best=D.i[o[:keep]]; stay=held[np.isin(held,best)]; new=[x for x in best if x not in set(stay)][:k-len(stay)]; now=np.r_[stay,new].astype(int); t=D.rows[w]
        for x in held:
            if x not in set(now): ages.append(t-born.pop(x))
        for x in new: born[x]=t
        target=np.zeros(D.N); target[now]=1/k; cost=np.full(D.N,.0025); cost[D.i[s]]=D.cost[s]; a=t+2; b=min(len(d),(D.rows[weeks[q+1]]+2) if q+1<len(weeks) else len(d)); fee=(np.abs(target-w0)*cost).sum(); v=target.copy(); val=1.
        for u in range(a,b):
            g=RET[u].copy(); dead=(LAST==u-1)&(v>0)&(u-1<len(d)-6); g[dead]=-hair[dead]; new_v=v*(1+g); n=1-v.sum()+new_v.sum() if u==a else (cash+new_v.sum()); prev=1. if u==a else tot
            if u==a: cash=1-v.sum()
            tot=cash+new_v.sum(); r[u]=tot/prev-1-(fee if u==a else 0); v=new_v
        w0=v/tot if b>a else target; held=now; log.append(np.abs(target-w0).sum())
    return r,ages,held
def base():
    r=np.zeros(len(d))
    for q,w in enumerate(wk):
        x=D.i[D.start[w]:D.start[w+1]]; a=D.rows[w]+2; b=(D.rows[wk[q+1]]+2) if q+1<len(wk) else len(d); g=RET[a:b][:,x].copy()
        for u in range(a,min(b,len(d))): z=(LAST[x]==u-1)&(u-1<len(d)-6); g[u-a][z]=-hair[x][z]
        r[a:a+len(g)]=g.mean(1)
    return r
def diff(x,y,a,b): m=(d>=a)&(d<=b); g=np.arange(m.sum())//5; return pd.Series(np.log1p(x[m])-np.log1p(y[m])).groupby(g).sum().values
def perf(x,a,b): x=x[(d>=a)&(d<=b)]; e=np.cumprod(1+x); return 100*(e[-1]**(252/len(x))-1),100*(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()
def alpha(x,a=A0,b=B0): m=(d>=a)&(d<=b); g=np.arange(m.sum())//5; y=pd.Series(x[m]).groupby(g).sum().values; s=pd.Series(SPY[m]).groupby(g).sum().values; X=np.column_stack([np.ones(len(y)),s]); c=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@c; return 5200*c[0],nw(c[0]+e),c[1]
if __name__=='__main__':
    avg=base(); O={n+m:sim(p,q) for n,p in SC.items() for m,q in (('m',mo),('w',wk))}; lk,ls=[],[]
    for s in(2,3):
        v=max(O,key=lambda k:nw(diff(O[k][0],avg,ST[1][0],ST[s-1][1]))); e,f=diff(O[v][0],avg,*ST[s]),diff(O[v][0],SPY,*ST[s]); lk.append(e); ls.append(f); print(f'stage {s}: locked {v} %.1f/%.0f average stock %.1f/%.0f SPY %.1f/%.0f | minus average %.1f t %.2f | minus SPY %.1f'%(*perf(O[v][0],*ST[s]),*perf(avg,*ST[s]),*perf(SPY,*ST[s]),5200*e.mean(),nw(e),5200*f.mean()))
    e,f=np.concatenate(lk),np.concatenate(ls); print('VERDICT minus average %.1f t %.2f, minus SPY %.1f t %.2f'%(5200*e.mean(),nw(e),5200*f.mean(),nw(f))); rows={}
    for k,x in {**{k:v[0] for k,v in O.items()},'average stock':avg,'SPY':SPY}.items(): e=diff(x,avg,A0,B0); f=diff(x,SPY,A0,B0); rows[k]=[*['%.1f/%.0f'%perf(x,*ST[s]) for s in ST],*np.round(perf(x,A0,B0),1),round(5200*e.mean(),1),round(nw(e),2) if k!='average stock' else 0,round(5200*f.mean(),1),*np.round(alpha(x)[:2],1),round(alpha(x)[2],2),int(np.median(O[k][1])) if k in O else '']
    print(pd.DataFrame(rows,index=['7/19-21','22-23','24-26','CAGR','DD','-avg','t','-SPY','alpha','t_a','beta','median days held']).T.to_string())
