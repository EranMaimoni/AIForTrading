import world_rounds as w
from rounds import nw
A,B='2007-01-01','2026-12-31'
for k,x in {'W12':w.OUT['W12'][0],'MR':w.OUT['MR'][0],'EQ':w.OUT['EQ'][0],'Nasdaq':w.r.Nasdaq.values,'50/50':(w.SPX+w.r.Nasdaq.values)/2,'S&P':w.SPX}.items():
    d=w.diff(x,A,B); print(k,'since 2007 CAGR/DD %.1f/%.0f'%w.perf(x,A,B),'minus S&P %.1f'%(5200*d.mean()),'t %.2f'%(nw(d,8) if k!='S&P' else 0),'after tax %.1f'%w.taxed(x,A,B,k in('W12','MR')))
