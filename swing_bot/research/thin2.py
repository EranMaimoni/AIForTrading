"""Do the two broken weeks matter for the information score of protocol 2?"""
import numpy as np,pandas as pd,info_rounds as I
from rounds import nw
D=I.Info(); p=np.load('../data/info_pred.npz')['S']; base=I.cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False); E=pd.Series(I.buffered(D,p)[0]-base,D.week_date); F=pd.Series(I.cohorts(D,lambda w:I.top(D,p,w) if np.isfinite(p[D.start[w]:D.start[w+1]]).any() else None,True)-base,D.week_date)
bad=np.zeros(D.W,bool)
for k in np.flatnonzero(np.diff(D.start)<900): bad[k:k+4]=True
for n,e in (('S+',E),('S',F)):
    for a,b in (*I.STAGES.values(),(I.STAGES[2][0],I.STAGES[3][1])): q=(e.index>=a)&(e.index<=b); print(n,a[:7],b[:7],'all weeks %+.1f t %.2f | without the broken weeks %+.1f t %.2f'%(5200*e[q].mean(),nw(e[q].values),5200*e[q&~bad].mean(),nw(e[q&~bad].values)))
