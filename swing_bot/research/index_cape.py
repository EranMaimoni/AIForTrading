import index_timing as t
f=(1+t.r).cumprod(); k=t.K; s=k[k>30].index; a=s[s>='2010'][0]; print('CAPE above 30 first since 2010:',a.date(),'yearly return since: %.1f%%'%t.perf(t.r[a:])[0]); o=s[s<'2010']; print('earlier days above 30:',o[0].date(),o[-1].date(),len(o))
p,m=t.p,t.m200; ab=(p>m)['1960':]; c=(ab!=ab.shift()).sum(); print('crossings of the 200-day average since 1960:',c)
