"""checks of the rank buffer; prints nothing about the contestants"""
from rounds import *
D=Data(20); rnd=np.random.default_rng(5).random(len(D.w)).astype(np.float32)
r,b=buffered(D,rnd); q=slice(300,1600); print('random ranks: bought per week',round(b[q].mean(),3),'(expected about 0.8: a random name stays in the best 200 of 1000 one week in five)')
r,b=buffered(D,rnd,k=50,keep=1000); print('no selling: bought per week',round(b[q].mean(),4))
o=np.where(D.has_y,D.y,-9.).astype(np.float32); r,b=buffered(D,o); base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False); print('oracle with buffer %/yr',round(5200*np.nanmean((r-base)[q])),'bought',round(b[q].mean(),2))
# by hand, one week
w=700; p=rnd; order=D.i[top(D,p,w,200)]; order1=D.i[top(D,p,w+1,200)]; held=order[:50]; stay=held[np.isin(held,order1)]; new=order1[~np.isin(order1,stay)][:50-len(stay)]; print('stay',len(stay),'new',len(new),'disjoint',len(np.intersect1d(stay,new))==0,'total',len(stay)+len(new))
bot=Bot(D); u=lambda w:np.arange(D.start[w],D.start[w+1]); x=bot.run(u,'2010-01-01','2010-12-31',n=50); y=bot.run(u,'2010-01-01','2010-12-31',n=50,keep=u); z=bot.run(u,'2010-01-01','2010-12-31',n=50,keep=lambda w:top(D,rnd,w,200)); print('bot 2010 random %.1f | keep everything %.1f | keep a random fifth (more costs) %.1f'%tuple(100*(v[:,-1].mean()/1e4-1) for v in (x,y,z)))
