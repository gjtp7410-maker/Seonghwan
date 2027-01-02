import pickle,numpy as np,sys
sys.path[:0]=['/home/claude/seonghwan']
o=pickle.load(open('/tmp/dl/old.pkl','rb'));i=np.flatnonzero((o['code']=='053800')&(o['day']>=20260910)&(o['day']<=20261010))
for x in i: print(o['day'][x],'RS',o['rs'][x],'120이격',round(float(o['g'][x]),2),'1일',round(float(o['r1'][x]),2),'차트',o['S']['최종']['chart'][x],'공통',o['S']['최종']['all'][x],'이론',o['S']['최종']['th'][x])
Gp=pickle.load(open('/tmp/dl/G.pkl','rb'));j=list(Gp['K']).index('053800')
import os;os.chdir('/tmp/dl')
from sigA import load
d,mc,hal=load('053800');c=d.close;m=c.rolling(120).mean();k=c.index.get_loc('2026-09-18')
print(c.iloc[k-3:k+2],m.iloc[k-3:k+2]);print('거래정지일',hal[k-130:k+1].sum())
g=Gp['G'];t=np.searchsorted(Gp['dy'],20260918);print('예전 g120',g['g120'][t-3:t+2,j],g['r1'][t-3:t+2,j])
