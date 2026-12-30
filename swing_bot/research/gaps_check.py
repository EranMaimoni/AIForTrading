import numpy as np,gaps_rounds as g
W=g.V[5,5]; d=g.d; m=(d>=g.s.A0)&(d<=g.s.B0); used=(np.abs(g.raw)>.5)&(W!=0)&g.s.V; print('cut moves that were held:',used.sum())
for lim in(.1,.2,.5): x=(W*np.clip(g.O,-lim,lim)).sum(1); print('limit',lim,'gap 5d hold 5d, no cost %+.1f t %.2f'%g.t_(x,g.s.A0,g.s.B0))
tr=np.abs(np.diff(W,axis=0,prepend=0)); print('our average cost per $ traded: %.1f bp'%(1e4*(tr*g.cost)[m].sum()/tr[m].sum()))
for n,w in (('long side',np.maximum(W,0)),('short side',np.minimum(W,0))): print(n,'%+.1f'%(25200*(w*g.O)[m].sum(1).mean()))
