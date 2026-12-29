"""Everything opened: the claims from the posts as paired comparisons over the 28 test years, and the record of the locked versions."""
from rounds import *
E=pd.read_pickle('../data/rounds_E.pkl'); Y=E.index.year.values
def cmp(name,a,b):
    d=pd.concat([E[x]-E[y] for x,y in zip(a,b)],axis=1).mean(axis=1); s=[round(5200*d[(Y>=p)&(Y<=q)].mean(),1) for p,q in STAGES.values()]
    yr=d.groupby(Y).mean(); print(f'{name}: {5200*d.mean():+.1f} %/yr, t {nw(d):.1f}, better in {(yr>0).sum()} of {len(yr)} years | by stage {s}')
V=['20','20+','20n','20n+','20nx','20nx+']
print('A minus B, net of costs, average over the pairs')
cmp('1. non-linear vs linear, same 3 years (N3-L3)',[f'N3@{v}' for v in V],[f'L3@{v}' for v in V])
cmp('   ... on cleaned data only',[f'N3@{v}' for v in V[2:]],[f'L3@{v}' for v in V[2:]])
cmp('1b. gross-type comparison without the buffer, cleaned',['N3@20n','N3@20nx'],['L3@20n','L3@20nx'])
cmp('2. common noise removed vs not (linear models)',[f'{m}@20n{p}' for m in ('S','L1','L3','L10','LU3','A') for p in ('','+')],[f'{m}@20{p}' for m in ('S','L1','L3','L10','LU3','A') for p in ('','+')])
cmp('   ... non-linear models',[f'{m}@20n{p}' for m in ('N3','K') for p in ('','+')],[f'{m}@20{p}' for m in ('N3','K') for p in ('','+')])
cmp('2b. weights limited to the economic story vs free (L3-LU3)',[f'L3@{v}' for v in V],[f'LU3@{v}' for v in V])
cmp('2c. story only, nothing learned, vs learned (S-L3)',[f'S@{v}' for v in V],[f'L3@{v}' for v in V])
cmp('3. non-linear blend of linear models vs their plain average (K-A)',[f'K@{v}' for v in V],[f'A@{v}' for v in V])
cmp('4. one year of history vs three (L1-L3)',[f'L1@{v}' for v in V],[f'L3@{v}' for v in V])
cmp('4b. one year vs ten (L1-L10)',[f'L1@{v}' for v in V],[f'L10@{v}' for v in V])
cmp('5. relearn weekly, half-life 13w vs 156w',['W13@20nx','W13@20nx+'],['W156@20nx','W156@20nx+'])
cmp('5b. similar market periods vs 156w memory',['R@20nx','R@20nx+'],['W156@20nx','W156@20nx+'])
cmp('5c. similar periods vs relearn yearly on 3 years',['R@20nx','R@20nx+'],['L3@20nx','L3@20nx+'])
print()
lock={2:'L3@20+',3:'LU3@20n+',4:'RU@20nx+'}; z=pd.concat([E[v][(Y>=STAGES[s][0])&(Y<=STAGES[s][1])] for s,v in lock.items()]); 
for s,v in lock.items():
    q=(Y>=1999)&(Y<STAGES[s][0]); r=(Y>=STAGES[s][0])&(Y<=STAGES[s][1]); print(f'stage {s}: {v}  before {5200*E[v][q].mean():+.1f} (t {nw(E[v][q]):.2f})  ->  unseen {5200*E[v][r].mean():+.1f} (t {nw(E[v][r]):.2f})')
yr=z.groupby(z.index.year).mean(); print(f'locked versions together, 2006-2026: {5200*z.mean():+.1f} %/yr, t {nw(z):.2f}, positive in {(yr>0).sum()} of {len(yr)} years')
T=pd.DataFrame({'t':E.apply(nw),**{f's{s}':5200*E[(Y>=a)&(Y<=b)].mean() for s,(a,b) in STAGES.items()},'2006+':5200*E[Y>=2006].mean(),'t 2006+':E[Y>=2006].apply(nw)})
print('\nall 28 years, best by t'); print(T.sort_values('t',ascending=False).head(12).round(2).to_string()); print('\nbest since 2006'); print(T.sort_values('t 2006+',ascending=False).head(8).round(2).to_string()); print('versions positive since 2006:',int((T['2006+']>0).sum()),'of',len(T),'| mean',round(T['2006+'].mean(),1))
