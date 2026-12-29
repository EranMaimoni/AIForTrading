"""why did the versions lose? uses test years of stages 1-2 only"""
from rounds import *
D=Data(20); yr=D.year; S12={'1999-05':(1999,2005),'2006-12':(2006,2012)}
size=pd.Series(np.load('../data/rounds.npz')['mdv']).groupby(D.w).rank(ascending=False).values
def base_of(m): return cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1])[m[D.start[w]:D.start[w+1]]],False)
big=size<=500; allm=np.ones(len(size),bool); B={'all':base_of(allm),'big':base_of(big)}
rows=[]
for k,n in enumerate(NAMES[:10]):
    r={'signal':n}
    for u,m in (('all',allm),('big',big)):
        p=np.where(m,D.X[:,k]+1e-6*np.random.default_rng(0).random(len(size)),-9).astype(np.float32); g=cohorts(D,lambda w:top(D,p,w),False)-B[u]; c=cohorts(D,lambda w:top(D,p,w),True)-B[u]
        for t,(a,b) in S12.items():
            q=(yr>=a)&(yr<=b); r[f'{u} {t} gross']=5200*np.nanmean(g[q]); 
        q=(yr>=1999)&(yr<=2012); r[f'{u} cost']=5200*np.nanmean((g-c)[q])
    x=ic(D,D.X[:,k]); 
    for t,(a,b) in S12.items(): r['IC '+t]=1e4*np.nanmean(x[(yr>=a)&(yr<=b)])
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string(index=False))
P=dict(np.load('../data/rounds_pred20.npz')); e=wide(D,P,['L3+','L3'])[0]; q=(yr>=1999)&(yr<=2012); print((5200*e[q].groupby(yr[q]).mean()).round(1).T.to_string())
# how much of the picks' risk is common noise?
s,b=buffered(D,P['L3']); x=(s-B['all'])[q]; print('volatility of the 50-stock excess, %/yr',round(100*np.nanstd(x)*52**.5,1),'| 50 random stocks',round(100*np.nanstd((buffered(D,P['C'])[0]-B['all'])[q])*52**.5,1),'| bought per week',round(b[q].mean(),3))
