import numpy as np,pandas as pd
y=np.load('/tmp/fx/cap_y.npz');Y={k:y[k] for k in y.files};K=Y['K'].astype(str);N=Y['N'].astype(str);Q=Y['Q'].astype(str)
mx=pd.Series(Y['m']).groupby(Y['k']).max();pre=np.array([k[-1]!='0' or '스팩' in n for k,n in zip(K,N)]);use=[i for i in mx.index if mx[i]>=5000 and not pre[i]];print('5천억 넘은 적 있는 종목',len(use))
s=np.isin(Y['k'],use);o=np.lexsort((Y['d'][s],Y['k'][s]));g=lambda n:Y[n][s][o]
c=g('c').astype(float);np.savez('x_old.npz',k=K[g('k')],d=g('d'),o=g('o'),h=g('h'),l=g('l'),c=c,r=g('r'),v=np.where(c>0,g('a')*1e6/np.maximum(c,1),0),m=g('m')*1e8)
P=np.load('/tmp/fx/P.npz');T1=int(np.searchsorted(P['D'],20170101));D=P['D'][:T1];C=P['c'][:T1].astype(float);p=~np.array([k[-1]!='0' or '스팩' in n for k,n in zip(P['K'],P['N'])]);CF=pd.DataFrame(C).ffill().to_numpy()
lag=lambda a,n:np.vstack([np.full((n,a.shape[1]),np.nan),a[:-n]]);num=np.zeros_like(C);den=np.zeros_like(C);r0=None
for n,w in((63,2),(126,1),(189,1),(252,1)):
    x=C/lag(CF,n)-1;r0=x if r0 is None else r0;q=~np.isnan(x);num+=np.where(q,x,0)*w;den+=q*w
raw=np.where((den>0)&~np.isnan(r0)&p,num/np.where(den>0,den,1),np.nan);rs=(pd.DataFrame(raw).rank(axis=1,pct=True)*98+1).round().to_numpy(np.float32)
m60=pd.DataFrame(C).rolling(60).mean().to_numpy();ab=np.where(np.isnan(m60)|np.isnan(C)|~p,np.nan,(C>m60).astype(float));br=np.nanmean(ab,1)*100
A=pd.read_csv('/tmp/fx/as.csv.gz');ow=[]
for n in('^KS11','^KQ11'): z=A[A.s==n].set_index('d').close.dropna();z.index=z.index.astype(int);ow.append((z>z.rolling(60).mean()).reindex(D).ffill().fillna(False).to_numpy())
np.savez('g_old.npz',d=D,k=P['K'],rs=rs,ba=br,ow=np.array(ow).astype(bool).T);qd={K[i]:int(Q[i]=='KOSDAQ') for i in use};import json;json.dump(qd,open('qd.json','w'));print(D[0],D[-1])
