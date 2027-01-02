"""걷기 학습: 해마다 그 전까지 자료로만 배우고 다음 1년을 예측"""
import numpy as np,pandas as pd,sys,time
from sklearn.ensemble import HistGradientBoostingRegressor as G
P=np.load('P.npz');D,last,c,o=P['D'],P['last'],P['c'],P['o'];F=np.load('F.npz');X,names,E,MK,U=(F[k] for k in('X','names','ends','MK','U'));T,NK=c.shape
cf=pd.DataFrame(c).ffill().to_numpy();of=np.where(np.isfinite(o)&(o>0),o,np.nan);ob=pd.DataFrame(of).bfill().to_numpy();ob=np.where(np.isfinite(ob),ob,cf)
# 다음 날 시가에 사서 h일 뒤 종가
def fw(h):
    y=np.full((len(E),NK),np.nan,np.float32)
    for i,e in enumerate(E):
        if e+1>=T: continue
        y[i]=cf[min(e+h,T-1)]/ob[e+1]-1 if e+h<T else np.nan
    return y
def rk(M):  # 그날 살 수 있는 종목 안에서 순위 0~1
    M=np.where(U,M,np.nan);return pd.DataFrame(M).rank(axis=1,pct=True).to_numpy(np.float32)
Y={h:fw(h) for h in(20,60,120)};XR=np.stack([rk(X[:,:,j]) for j in range(X.shape[2])],-1)
yr=D[E]//10000;wi,ki=np.nonzero(U&(D[E]>=20060101)[:,None]);print('줄',len(wi))
Z=XR[wi,ki];tgt=np.nanmean(np.stack([rk(Y[h]) for h in(20,60,120)]),0)
Zm=np.concatenate([Z,X[wi,ki][:,[list(names).index(n) for n in('vol60','hi250','r250','lm','la')]],MK[wi]],1)
y=tgt[wi,ki];pred=np.full(U.shape,np.nan,np.float32);ye=yr[wi]
for Yv in range(2010,2027):
    cut=np.searchsorted(E,np.searchsorted(D,Yv*10000)-121);tr=(wi<cut)&np.isfinite(y);te=ye==Yv;p=0;t0=time.time()
    for sd in range(3):
        g=G(max_iter=150,learning_rate=.04,max_leaf_nodes=24,min_samples_leaf=400,l2_regularization=5,max_features=.35,random_state=sd);g.fit(Z[tr],y[tr]);p=p+g.predict(Z[te])
    pred[wi[te],ki[te]]=p/3;q=np.flatnonzero(te);r=Y[60][wi[q],ki[q]];df=pd.DataFrame(dict(w=wi[q],p=p/3,r=r)).dropna()
    if len(df): df['d']=df.groupby('w').p.rank(pct=True);a=df.groupby(pd.cut(df.d,[0,.1,.5,.9,.97,1])).r.mean()*100;print(Yv,int(tr.sum()),'60일 수익 % 아래10/중/중상/90~97/위3',a.round(1).to_list(),f'{time.time()-t0:.0f}s',flush=True)
np.save('pred1.npy',pred)
