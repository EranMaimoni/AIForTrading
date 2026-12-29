"""After stage 2: G = every family of information counts the same (analysts, reports, calendar, options); b = only the 500 most traded stocks."""
import numpy as np,pandas as pd,info_rounds as I
D=I.Info(); P=dict(np.load('../data/info_pred.npz')); z=np.load('../data/info.npz',allow_pickle=True); big=pd.Series(z['mdv']).groupby(D.w).rank(ascending=False).values<=500; k=D.names.index
FAM=[['rank','rev4','rev12','recent','sales12'],['surprise','reaction'],['soon'],['cheapvol']]
def z1(v): s=pd.Series(v).groupby(D.w).std().reindex(range(D.W)).fillna(1).values; return v/np.where(s>0,s,1)[D.w]
g=sum(z1(sum(D.X[:,k(n)] for n in f)) for f in FAM); live=D.week_date[D.w]>=I.HALVES[0]
P['G']=np.where(live,g,np.nan).astype(np.float32); P['Sb']=np.where(big,P['S'],np.nan).astype(np.float32); P['Gb']=np.where(big,P['G'],np.nan).astype(np.float32); np.savez('../data/info_pred.npz',**P)
