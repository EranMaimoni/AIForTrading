"""The verdict fixed in advance: the locked versions (L+ in stage 2, Gb in stage 3) together."""
import numpy as np,pandas as pd,info_rounds as I
from rounds import cohorts,buffered,nw,top
D=I.Info(); P=dict(np.load('../data/info_pred.npz')); base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False); d=D.week_date
def ex(n):
    p=P[n.rstrip('+')]; return (buffered(D,p)[0] if n.endswith('+') else cohorts(D,lambda w:top(D,p,w) if np.isfinite(p[D.start[w]:D.start[w+1]]).any() else None,True))-base
l,g=ex('L+'),ex('Gb'); a=(d>='2022-01-01')&(d<='2023-12-31'); b=(d>='2024-01-01'); x=np.r_[l[a],g[b]]; print('locked versions, stages 2-3: %.1f %%/yr, t %.2f, weeks %d'%(5200*np.nanmean(x),nw(x),np.isfinite(x).sum()))
z=np.load('../data/info.npz',allow_pickle=True); big=pd.Series(z['mdv']).groupby(D.w).rank(ascending=False).values<=500; b500=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1])[big[D.start[w]:D.start[w+1]]],False); q=d>='2019-07-01'; h=ex('Gb')+base-b500
for n,(u,v) in I.STAGES.items(): k=(d>=u)&(d<=v); print('stage',n,'Gb against the average of the 500 biggest %.1f (t %.2f); 500 biggest minus 1000: %.1f'%(5200*np.nanmean(h[k]),nw(h[k]),5200*np.nanmean((b500-base)[k])))
