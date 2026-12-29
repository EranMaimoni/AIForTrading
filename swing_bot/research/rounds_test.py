"""Sanity checks of the rounds. Prints nothing about the contestants."""
import numpy as np, pandas as pd
from rounds import *
from rounds_data import signal_rows, SIGNALS, EXTRA
D=Data()
for Y in (1999,2010,2026):
    for n in (1,3,10):
        w=D.train_weeks(Y,n); assert (D.dates[D.rows[w]+20]<pd.Timestamp(Y,1,1)).all() and D.year[w].min()>=Y-n; print(Y,n,'build weeks',len(w),D.week_date[w[0]].date(),'to',D.week_date[w[-1]].date())
o=np.where(D.has_y,D.y,-9.); rnd=np.random.default_rng(5).random(len(D.w)); E,b=wide(D,{'oracle':o,'random':rnd},['oracle','random']); print('oracle excess %/yr',round(5200*E.oracle.mean()),'IC',round(np.nanmean(ic(D,o)),3),'| random excess %/yr',round(5200*E.random.mean(),2),'t',round(nw(E.random),1),'IC',round(np.nanmean(ic(D,rnd)),4))
# no look-ahead: destroy everything after a date, the signals up to that date must not change
z=np.load('../data/panel95.npz',allow_pickle=True); j=np.arange(0,5507,11); C=np.where(z['valid'],z['c'],np.nan)[:,j].astype(np.float32); H=z['h'][:,j]; V=z['valid'][:,j]; dv=z['dv'][:,j]; M=D.spy.astype(float); rows=D.rows; k=900
a=signal_rows(C,H,dv,V,M,rows[:k],len(SIGNALS)+len(EXTRA)); t=rows[k-1]+1; C2,H2,dv2,M2=C.copy(),H.copy(),dv.copy(),M.copy(); C2[t:]*=7; H2[t:]*=9; dv2[t:]*=100; M2[t:]*=3; b2=signal_rows(C2,H2,dv2,V,M2,rows[:k],len(SIGNALS)+len(EXTRA)); print('signals unchanged by the future',np.array_equal(a,b2,equal_nan=True))
# one signal by hand
s=np.flatnonzero(np.isfinite(a[0,-1]))[3]; ix=np.flatnonzero(V[:rows[k-1]+1,s]); c=C[ix,s].astype(float); print('momentum by hand',round(c[-22]/c[-253]-1,5),round(float(a[0,-1,s]),5),'high52',round(c[-1]/H[ix[-252:],s].max(),5),round(float(a[2,-1,s]),5),'rev5',round(-(c[-1]/c[-6]-1),5),round(float(a[3,-1,s]),5))
m=M[ix]; r=c[1:]/c[:-1]-1; q=m[1:]/m[:-1]-1; print('beta by hand',round(np.cov(r[-252:],q[-252:],ddof=0)[0,1]/q[-252:].var(),5),round(-float(a[9,-1,s]),5))
bot=Bot(D); u=lambda w:np.arange(D.start[w],D.start[w+1]); x=bot.run(u,'2010-01-01','2010-12-31',n=50); y=bot.run(lambda w:top(D,o,w),'2010-01-01','2010-12-31',n=50); print('bot 2010: random',round(100*(x[:,-1].mean()/1e4-1),1),'% | knows the future',round(100*(y[:,-1].mean()/1e4-1)),'%')
