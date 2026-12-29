"""Weekly-decision portfolio simulator (same fill rules as engine.py).
 * decisions (new entries, trailing-stop update, time exit, rule exit) only at the close of sessions with dec[d]=True, filled at the next open
 * stop / target orders rest in the market every day; both touched on one day -> stop first; gaps fill at the open
 * many independent books run in parallel: mode 0 = take the best `score`, mode 1 = random pick among eligible names
"""
import numpy as np, numba as nb
STOP,TARGET,TIME,RULE,DELIST,OPENEND=1,2,3,4,5,6
@nb.njit(cache=True)
def _book(O,H,L,C,A,valid,rule,hair,cost,score,dec,t0,t1,slots,sm,tm,tr,maxd,riskf,wmax,maxnew,rf,comm,eq0,mode,seed,eq,expo,tri,tre,trx,trr,trw):
    np.random.seed(seed); N=O.shape[1]
    I=np.full(slots,-1,np.int64); SH=np.zeros(slots); ST=np.zeros(slots); TG=np.zeros(slots); E=np.zeros(slots,np.int64); PX=np.zeros(slots); HC=np.zeros(slots); LA=np.zeros(slots); FL=np.zeros(slots,np.int8); C0=np.zeros(slots); MI=np.zeros(slots,np.int64)
    cash=eq0; equity=eq0; pi=np.full(slots,-1,np.int64); pa=np.zeros(slots); pc=np.zeros(slots); np_=0; n=0; held=np.zeros(N,np.bool_); cap=len(tri)
    cand=np.zeros(N,np.int64)
    for d in range(t0,t1):
        cash*=(1+rf[d])
        for s in range(slots):
            i=I[s]
            if i<0: continue
            if not valid[d,i]:
                MI[s]+=1
                if MI[s]>=10:
                    xp=LA[s]*(1-hair[i]); cash+=SH[s]*xp*(1-C0[s])-comm
                    if n<cap: tri[n]=i; tre[n]=E[s]; trx[n]=d; trr[n]=xp*(1-C0[s])/(PX[s]*(1+C0[s]))-1; trw[n]=DELIST; n+=1
                    I[s]=-1; held[i]=False
                continue
            MI[s]=0; o=O[d,i]; xp=np.nan; w=0
            if FL[s]>0: xp=o; w=FL[s]
            elif o<=ST[s]: xp=o; w=STOP
            elif o>=TG[s]: xp=o; w=TARGET
            if w>0:
                cx=C0[s]*(0.5 if w==TARGET else 1.0); cash+=SH[s]*xp*(1-cx)-comm
                if n<cap: tri[n]=i; tre[n]=E[s]; trx[n]=d; trr[n]=xp*(1-cx)/(PX[s]*(1+C0[s]))-1; trw[n]=w; n+=1
                I[s]=-1; held[i]=False
        for p in range(np_):
            i=pi[p]
            if i<0 or not valid[d,i] or held[i]: continue
            s=-1
            for q in range(slots):
                if I[q]<0: s=q; break
            if s<0: break
            px=O[d,i]; a=pa[p]; c0=pc[p]
            if not (px>0) or not (a>0): continue
            dist=sm*a/px if sm>0 else 0.2
            w_=min(wmax,riskf/dist) if riskf>0 else 1.0/slots
            val=min(w_*equity,max(0.0,cash-comm)/(1+c0))
            if val<0.25*equity/slots: continue
            cash-=val*(1+c0)+comm
            I[s]=i; held[i]=True; SH[s]=val/px; PX[s]=px; E[s]=d; ST[s]=px-sm*a if sm>0 else -1.0; TG[s]=px+tm*a if tm>0 else np.inf
            HC[s]=px; LA[s]=px; FL[s]=0; C0[s]=c0; MI[s]=0
        np_=0
        inv=0.0; free=0
        for s in range(slots):
            i=I[s]
            if i<0: free+=1; continue
            if not valid[d,i]: inv+=SH[s]*LA[s]; continue
            h=H[d,i]; l=L[d,i]; c=C[d,i]; xp=np.nan; w=0
            if l<=ST[s]: xp=ST[s]; w=STOP
            elif h>=TG[s]: xp=TG[s]; w=TARGET
            if w>0:
                cx=C0[s]*(0.5 if w==TARGET else 1.0); cash+=SH[s]*xp*(1-cx)-comm
                if n<cap: tri[n]=i; tre[n]=E[s]; trx[n]=d; trr[n]=xp*(1-cx)/(PX[s]*(1+C0[s]))-1; trw[n]=w; n+=1
                I[s]=-1; held[i]=False; free+=1; continue
            LA[s]=c; HC[s]=max(HC[s],c); inv+=SH[s]*c
            if dec[d]:
                if d-E[s]+1>=maxd: FL[s]=TIME; free+=1
                elif rule[d,i]: FL[s]=RULE; free+=1
                elif tr>0: ST[s]=max(ST[s],HC[s]-tr*A[d,i])
        equity=cash+inv; eq[d-t0]=equity; expo[d-t0]=inv/equity
        k=min(free,maxnew)
        if k>0 and dec[d] and d+1<t1:
            m=0
            for i in range(N):
                v=score[d,i]
                if v==v and not held[i] and valid[d,i]: cand[m]=i; m+=1
            for _ in range(min(k,m)):
                if mode==1: j=np.random.randint(0,m)
                else:
                    j=0
                    for q in range(1,m):
                        if score[d,cand[q]]>score[d,cand[j]]: j=q
                b=cand[j]; pi[np_]=b; pa[np_]=A[d,b]; pc[np_]=cost[d,b]; np_+=1
                m-=1; cand[j]=cand[m]
    for s in range(slots):   # open positions, marked at last price
        i=I[s]
        if i>=0 and n<cap: tri[n]=i; tre[n]=E[s]; trx[n]=t1-1; trr[n]=LA[s]*(1-C0[s])/(PX[s]*(1+C0[s]))-1; trw[n]=OPENEND; n+=1
    return n
@nb.njit(cache=True,parallel=True)
def books(O,H,L,C,A,valid,rule,hair,cost,score,dec,t0,t1,slots,sm,tm,tr,maxd,riskf,wmax,maxnew,rf,comm,eq0,mode,seeds,cap):
    B=len(seeds); T=t1-t0; EQ=np.zeros((B,T)); EX=np.zeros((B,T)); TI=np.full((B,cap),-1,np.int64); TE=np.zeros((B,cap),np.int64); TX=np.zeros((B,cap),np.int64); TR=np.full((B,cap),np.nan); TW=np.zeros((B,cap),np.int8); NN=np.zeros(B,np.int64)
    for b in nb.prange(B):
        NN[b]=_book(O,H,L,C,A,valid,rule,hair,cost,score,dec,t0,t1,slots,sm,tm,tr,maxd,riskf,wmax,maxnew,rf,comm,eq0,mode,seeds[b],EQ[b],EX[b],TI[b],TE[b],TX[b],TR[b],TW[b])
    return EQ,EX,TI,TE,TX,TR,TW,NN
