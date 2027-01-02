exec(open('/tmp/dl/sz.py').read().split("six('096530'")[0])
from sigB import *
d,mc,hal=load('096530')
t=np.searchsorted(d.index.strftime('%Y%m%d').astype(int),20191118);W,_=grp(d.iloc[:t+1],'W');w=W.drop(columns='n0');w.index=w.index.to_timestamp(how='end').normalize()
from score import ind40,BN
for n_ in(60,100,150,200,250,300,301,350,400,450): y=ind40({k_:w.tail(n_)[k_].to_numpy(float) for k_ in('open','high','low','close','volume')})[0][:,BN.index('레인지필터')];print(n_,y[-6:].astype(int))
