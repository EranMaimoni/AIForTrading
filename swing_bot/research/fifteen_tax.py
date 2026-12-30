import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import fifteen as q
import index_timing as t,pandas as pd
p,r,b=t.p,t.r,t.bill; S=slice('1960','2026')
def sig(n): return ((p>p.rolling(n).mean()).astype(float).where(t.end).ffill().fillna(0)).shift(2).fillna(0)
print('average, monthly check: before tax / worst fall / after 25% tax; 1960-2026, then after tax by period')
for L in(1,2,3):
    for n in(0,100,150,200,250,300):
        if n==0 and L==3: continue
        w=sig(n) if n else pd.Series(1.,p.index); x=q.lev(L); y=w*x+(1-w)*b-.0005*L*w.diff().abs().fillna(0); a,d=t.perf(y[S]); print(f'{L}x','always   ' if not n else f'avg {n:3}  ','%5.1f %4.0f %5.1f'%(a,d,t.taxed(w[S],x[S],b[S])),['%.1f'%t.taxed(w[c:e],x[c:e],b[c:e]) for c,e in(('1960','1989'),('1990','2007'),('2008','2026'))])
