"""what changed over time? uses test years of stages 1-3 only"""
from rounds import *
D,Dn=Data(20),Data(20,True); yr=D.year; S={'99-05':(1999,2005),'06-12':(2006,2012),'13-19':(2013,2019)}
rows=[]
for k,n in enumerate(NAMES):
    a,b=ic(D,D.X[:,k]),ic(Dn,Dn.X[:,k]+1e-7*D.i); r={'signal':n}
    for t,(x,y) in S.items(): q=(yr>=x)&(yr<=y); r['raw '+t]=1e4*np.nanmean(a[q]); r['clean '+t]=1e4*np.nanmean(b[q]); r['t '+t]=nw(b[q])
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string(index=False))
c=pd.Series(D.cost).groupby(D.year[D.w]).mean()*1e4; print('average one-way cost, bps:',c.loc[1999:2019].round(0).astype(int).to_dict())
P=dict(np.load('../data/rounds_pred20n.npz')); base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False)
for m in ('L1','L3','L10','LU3','S','A','N3','K'):
    out=[]
    for t,(x,y) in S.items():
        q=(yr>=x)&(yr<=y); g=cohorts(D,lambda w:top(D,P[m],w),False)-base; p=np.where(np.isfinite(P[m]),P[m],0); lo=cohorts(D,lambda w:top(D,-p,w),False)-base; r,b=buffered(D,P[m]); out+=[round(5200*np.nanmean(g[q]),1),round(nw(g[q]),1),round(5200*np.nanmean(lo[q]),1),round(b[q].mean()*52,1)]
    print(m,'| per stage: gross excess of the 50 best, its t, gross excess of the 50 worst, portfolio replacements a year with the buffer:',out)
