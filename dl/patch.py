import numpy as np,pandas as pd
a=np.load('/tmp/st/vol.npz');b=np.load('/tmp/st/vol2.npz');k=np.r_[a['k'].astype(str),b['k'].astype(str)];d=np.r_[a['v'][:,0].astype(int),b['d'].astype(int)];v=np.vstack([a['v'][:,1:5],b['v'][:,1:5]]);m=d>=20260901
V=pd.DataFrame(v[m],columns=list('ohlc'),index=pd.MultiIndex.from_arrays([k[m],d[m]]));V=V[~V.index.duplicated()]
z=dict(np.load('/tmp/dl/x2.npz'));i=np.flatnonzero(z['d']>=20260901);q=V.reindex(pd.MultiIndex.from_arrays([z['k'][i].astype(str),z['d'][i]]));old=z['c'][i].astype(float);n=q['c'].to_numpy();ok=(n>0)&(np.abs(n/old-1)<.3)&(z['o'][i]>0)
f=np.ones(len(z['d']));f[i[ok]]=n[ok]/old[ok];print('바뀐 날',(np.abs(f-1)>1e-5).sum(),'첫 날',z['d'][np.flatnonzero(np.abs(f-1)>1e-5)].min())
x=pd.Series(z['d'][np.abs(f-1)>1e-5]//100).value_counts().sort_index();print(x.to_dict())
for w in 'ohl': t=z[w].astype(float);t[i[ok]]=q[w].to_numpy()[ok];z[w]=t
z['c']=z['c'].astype(float)*f;same=np.r_[False,z['k'][1:]==z['k'][:-1]];pf=np.where(same,np.r_[1,f[:-1]],1);z['r']=((1+np.nan_to_num(z['r']).astype(float)/100)*f/pf-1)*100
np.savez('/tmp/dl/x3.npz',**z)
M=dict(np.load('/tmp/cl/m.npz',allow_pickle=True));D=M['D'];C=M['c'].astype(float).copy();rw=M['raw'];t0=np.searchsorted(D,20260901);n_=0
piv=V['c'].unstack(0).reindex(index=D[t0:])
for j,c in enumerate(M['K'].astype(str)):
    if c in piv.columns:
        y=piv[c].to_numpy();o=rw[t0:,j];g=(y>0)&(np.abs(y/o-1)<.3);C[t0:,j]=np.where(g,C[t0:,j]*y/o,C[t0:,j]);n_+=g.sum()
print('RS용 바꾼 칸',n_);np.save('/tmp/dl/C3.npy',C)
