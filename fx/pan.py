import numpy as np,pandas as pd
y=np.load('cap_y.npz');Y={k:y[k] for k in y.files};print(len(Y['k']),len(Y['K']),Y['d'].min(),Y['d'].max(),set(Y['Q']))
Z=np.load('/tmp/cl/m.npz',allow_pickle=True);D2=Z['D'];K2=Z['K'].astype(str)
K=np.array(sorted(set(Y['K'].astype(str))|set(K2)));ix={k:i for i,k in enumerate(K)};D1=np.unique(Y['d']);D1=D1[D1<D2[0]];D=np.r_[D1,D2];T,N=len(D),len(K);T1=len(D1);print(T,N,T1)
m2=np.array([ix[k] for k in K2]);km=np.array([ix[k] for k in Y['K'].astype(str)]);A={}
sel=Y['d']<D2[0];t=np.searchsorted(D,Y['d'][sel]);j=km[Y['k'][sel]]
raw={}
for n in 'ohlcram':
    M=np.full((T,N),np.nan,np.float32);M[t,j]=Y[n][sel];raw[n]=M
hal=~(raw['o'][:T1]>0)
c=raw['c'][:T1].astype(float);r=raw['r'][:T1].astype(float)/100;cf=pd.DataFrame(c).ffill().to_numpy();pc=np.vstack([np.full((1,N),np.nan),cf[:-1]]);q=c/pc-1;r=np.where(np.abs(q-r)<2e-4,q,r)
lr=np.where(np.isnan(c)|np.isnan(pc),0,np.log1p(np.clip(np.nan_to_num(r),-.95,5)));cum=np.cumsum(lr,0)
base=np.ones(N);C2=Z['c'].astype(float);first=np.full(N,np.nan)
# 2016-01-04 값으로 이음: 첫 날 등락률로 전날 값을 거꾸로
t0=np.searchsorted(Y['d'],0);s16=Y['d']==D2[0];r16=np.full(N,np.nan);c16=np.full(N,np.nan);r16[km[Y['k'][s16]]]=Y['r'][s16]/100;c16[km[Y['k'][s16]]]=Y['c'][s16]
a2=np.full(N,np.nan);a2[m2]=C2[0]
end=np.where(~np.isnan(a2)&~np.isnan(r16),a2/(1+r16),cf[-1]);adj=np.exp(cum-cum[-1])*end;adj=np.where(np.isnan(c),np.nan,adj);f=adj/c
out={}
for n,z in(('o','o'),('h','h'),('l','l'),('c','c')):
    M=np.full((T,N),np.nan,np.float32);v=raw[n][:T1]*f;M[:T1]=np.where(hal,np.nan,v) if n!='c' else adj
    M[np.ix_(range(T1,T),m2)]=Z[z];out[n]=M
a=raw['a'][:,:].copy()*1e6;a[np.ix_(range(T1,T),m2)]=Z['a'];m=raw['m'].copy();mm=Z['m'].astype(float);print('시총 단위',np.nanmedian(mm[0]),np.nanmedian(m[T1-1]));sc=1 if abs(np.log(np.nanmedian(mm[0])/np.nanmedian(m[T1-1])))<1 else 1e-8;m[np.ix_(range(T1,T),m2)]=mm*sc
rc=raw['c'].copy();rc[np.ix_(range(T1,T),m2)]=Z['raw']
C=out['c'];last=T-1-np.argmax(~np.isnan(C[::-1]),0)
nm=dict(zip(Y['K'].astype(str),Y['N'].astype(str)));nm.update(zip(K2,Z['N'].astype(str)));mk=dict(zip(Y['K'].astype(str),Y['Q'].astype(str)));mk.update(zip(K2,Z['Q'].astype(str)))
np.savez('P.npz',D=D,K=K,N=np.array([nm[k] for k in K]),Q=np.array([mk[k] for k in K]),last=last,o=out['o'],h=out['h'],l=out['l'],c=C,a=a.astype(np.float32),m=m,raw=rc)
# 검산
x=C[T1-3:T1+3];print('삼성전자',C[[T1-1,T1],ix['005930']],[round(float(C[np.searchsorted(D,z),ix['005930']])) for z in(20080102,20081024,20120102)]);j=np.log(C[1:]/C[:-1]);print('하루 ±40% 넘는 칸',int((np.abs(j)>.4).sum()),'앞',int((np.abs(j[:T1])>.4).sum()))
for z in range(2005,2027,2): print(z,int(np.isfinite(C[np.searchsorted(D,z*10000+701)]).sum()),end=' ')
