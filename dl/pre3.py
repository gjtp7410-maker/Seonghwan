from eng import *
import numpy as np,pandas as pd
P=~PREF;C=np.load('/tmp/dl/C3.npy');CF=pd.DataFrame(C).ffill().to_numpy();r=[C/lag(CF,n)-1 for n in(63,126,189,252)];w=[2,1,1,1];num_=np.zeros_like(C);den=np.zeros_like(C)
for x,a in zip(r,w): g=~np.isnan(x);num_+=np.where(g,x,0)*a;den+=g*a
raw=np.where((den>0)&~np.isnan(r[0])&P,num_/np.where(den>0,den,1),np.nan)
import pandas as pd
live=LAST==T-1
rs_all=(pd.DataFrame(raw).rank(axis=1,pct=True)*98+1).round().to_numpy();rs_live=(pd.DataFrame(np.where(live,raw,np.nan)).rank(axis=1,pct=True)*98+1).round().to_numpy()
m60=roll(C,60,'mean');ab=np.where(np.isnan(m60)|np.isnan(C)|~P,np.nan,(C>m60).astype(float));br=np.nanmean(ab,1)*100;brl=np.nanmean(np.where(live,ab,np.nan),1)*100
ow=[]
for n in('KOSPI','KOSDAQ'):
    q=bars(n);s=pd.Series(q[4],index=q[0].astype(int));ow.append((s>s.rolling(60).mean()).reindex(D).ffill().fillna(False).to_numpy())
np.savez('/tmp/dl/g3a.npz',d=D,k=K,rs=rs_all,rl=rs_live,br=br,brl=brl,ow=np.array(ow).astype(bool).T);print(np.nanmean(np.abs(br-brl)),np.nanmean(np.abs(rs_all-rs_live)[:,live]))
