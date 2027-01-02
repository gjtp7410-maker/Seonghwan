import sys,os,io,contextlib;sys.argv=['x']
exec(open('/tmp/old/simO.py').read().split("if __name__")[0]);Do=D.copy()
with contextlib.redirect_stdout(io.StringIO()):
    sys.path.insert(0,'/tmp/fx');import importlib;t6=importlib.import_module('t6')
d6=t6.d6;i,b=np.searchsorted(Do,20080101),np.searchsorted(Do,20161231,side='right');j=np.searchsorted(d6,Do[i]);m=t6.zM[j:j+b-i];e=t6.ze[j:j+b-i];assert (d6[j:j+b-i]==Do[i:b]).all();dd=Do[i:b];s=t6.s
def rep(n,z): y=dd//10000;print(n.ljust(24),s(z),{int(q)%100:round(float(np.prod(1+z[y==q])-1)*100) for q in np.unique(y)})
for u in('운 맞음(모르는 회사 넣음)','운 안 봄'):
    r=run(sig(2,use=U_[u]),DEF,t0=20080101,t1=20161231);print(u);rep('TOP5',np.r_[r['eq'][0]-1,r['eq'][1:]/r['eq'][:-1]-1]);rep('TOP5+ETF',t6.lay(r,e));rep('TOP5→M0.5:ETF0.5',t6.lay(r,.5*m+.5*e));rep('TOP5→M→ETF',t6.lay(r,m))
ks=q['^KS11'].reindex(Do).ffill().to_numpy()[i:b];rep('코스피',np.r_[0,ks[1:]/ks[:-1]-1])
