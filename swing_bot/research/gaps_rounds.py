"""Protocol 10a: long what lags its peers, short what ran ahead; residuals after 15 common factors."""
import numpy as np,pandas as pd,slow_rounds as s
from rounds import nw
D=s.D; T,N=s.RET.shape; o=pd.DataFrame(np.where(s.V,s.P['o'],np.nan)).ffill().values; O=np.zeros((T,N)); O[:-1]=o[1:]/o[:-1]-1; raw=O.copy(); O[~np.isfinite(O)]=0; cut=(np.abs(O)>.5)&s.V; O=np.clip(O,-.5,.5); R=s.RET
for j in np.flatnonzero((s.LAST>0)&(s.LAST<T-6)): O[s.LAST[j],j]=-s.hair[j]          # a dead stock: the haircut, once
V={(h,k):np.zeros((T,N),np.float32) for h in(1,5,21) for k in(1,5)}; cost=np.full((T,N),.0025,np.float32); wk=s.wk
for q,w in enumerate(wk):
    t=D.rows[w]; i=D.i[D.start[w]:D.start[w+1]]; e=min(T-1,D.rows[wk[q+1]] if q+1<len(wk) else T-1); X=R[t-251:t+1][:,i]; sd=X.std(0)+1e-9; ok=(sd>.003); i,X,sd=i[ok],X[:,ok]/sd[ok],sd[ok]; val,U=np.linalg.eigh(X@X.T); U=U[:,-15:]; L=X.T@U/np.sqrt(val[-15:]); Y=np.clip(R[t-20:e+1][:,i],-.5,.5)/sd; E=Y-(Y@L)@L.T; cs=np.vstack([np.zeros((1,len(i))),np.cumsum(E,0)]); cost[t:e+1][:,D.i[D.start[w]:D.start[w+1]]]=D.cost[D.start[w]:D.start[w+1]]
    for u in range(t,e):
        for h in(1,5,21):
            z=cs[u-t+21]-cs[u-t+21-h]; a=np.argpartition(z,100)[:100]; b=np.argpartition(-z,100)[:100]
            for k in(1,5):
                x=V[h,k]; x[u+1:u+1+k,i[a]]+=.01/k; x[u+1:u+1+k,i[b]]-=.01/k
d=s.d; out={}
for (h,k),W in V.items():
    g=(W*O).sum(1); tr=np.abs(np.diff(W,axis=0,prepend=0)); n=tr.sum(1); c=(tr*cost).sum(1); out[f'gap {h}d hold {k}d']=(g,g-n*.0001-.005/252,g-c-.005/252,n)
def t_(x,a,b): m=(d>=a)&(d<=b); e=pd.Series(x[m]).groupby(np.arange(m.sum())//5).sum().values; return 5200*e.mean(),nw(e)
if __name__=='__main__':
    print('daily moves above 50% that were cut:',int(cut.sum())); rows={}
    for n,(g,p,c,tn) in out.items(): m=(d>=s.A0)&(d<=s.B0); rows[n]=[f'{t_(x,a,b)[0]:+.1f} (t {t_(x,a,b)[1]:.1f})' for x,a,b in ((g,s.A0,s.B0),(p,s.A0,s.B0),(c,s.A0,s.B0),*((g,*s.ST[q]) for q in s.ST))]+[f'{tn[m].mean():.2f}',f'{1e4*g[m].mean()/tn[m].mean():.2f}bp']
    print(pd.DataFrame(rows,index=['no cost','1bp','our cost','no cost 7/19-21','22-23','24-26','traded a day','gross per $ traded']).T.to_string()); lk=[]
    for q in(2,3):
        v=max(out,key=lambda n:t_(out[n][2],s.ST[1][0],s.ST[q-1][1])[1]); a,b=s.ST[q]; m=(d>=a)&(d<=b); lk.append(pd.Series(out[v][2][m]).groupby(np.arange(m.sum())//5).sum().values); print(f'stage {q}: locked {v}: our cost %+.1f t %.2f | no cost %+.1f t %.2f'%(*t_(out[v][2],a,b),*t_(out[v][0],a,b)))
    e=np.concatenate(lk); print('VERDICT our cost %+.1f%%/yr t %.2f'%(5200*e.mean(),nw(e)))
