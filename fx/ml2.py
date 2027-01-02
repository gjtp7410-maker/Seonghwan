"""매매 결과(손절·추적 포함)를 배우는 걷기 학습. 해마다 그 전 자료로만"""
import sys;from lab import *
from sklearn.ensemble import HistGradientBoostingRegressor as G
import time
R=np.load('pay.npz');w,k=R['w'],R['k'];yr=D[E]//10000
pn=[n for n in nm];fn=['EY','OY','GA','SP','BP','CP','ROE','OPM','LEV','dO','dS','gO','gOt','acc','dN']
Z=np.concatenate([np.stack([rk(n)[w,k] for n in pn+fn],-1),np.stack([feat(n)[w,k] for n in('vol60','hi250','r250','dS','lm')],-1),F['MK'][w]],1).astype(np.float32);Z[~np.isfinite(Z)]=np.nan
TG={'a':('s15_tr25',0),'b':('s10_ma60',0),'c':('s10_tr30_arm20',1)}
P_={}
for t,(c,dm) in TG.items():
    y=np.clip(R[c],-.3,1.5);d=np.abs(R[c+'_d']);ok=np.isfinite(y)
    if dm: y=y-pd.Series(np.where(ok,y,np.nan)).groupby(w).transform('mean').to_numpy()
    p=np.full(U.shape,np.nan,np.float32);t0=time.time()
    for Y in range(2009,2027):
        c0=np.searchsorted(D,Y*10000);tr=ok&(E[w]+1+d<c0-1)&(E[w]<c0-60);te=yr[w]==Y
        # 아직 안 끝난 매매를 빼면 한쪽으로 쏠리므로 1년 반 전 것까지만
        tr=ok&(E[w]<c0-250);q=0;co=[i for i in range(Z.shape[1]) if np.isfinite(Z[tr,i]).sum()>20000]
        for sd in range(2): g=G(max_iter=120,learning_rate=.05,max_leaf_nodes=16,min_samples_leaf=800,l2_regularization=20,max_features=.3,random_state=sd,loss='squared_error');g.fit(Z[tr][:,co],y[tr]);q=q+g.predict(Z[te][:,co])
        p[w[te],k[te]]=q/2
    np.save(f'p2{t}.npy',p);P_[t]=p;print(t,round(time.time()-t0),flush=True)
np.savez('pred2.npz',**P_)
