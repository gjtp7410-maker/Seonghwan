import io,contextlib,os,sys
src=open('/tmp/dl/simC.py').read().split("CS=sorted")[0];sys.path[:0]=['/tmp/dl']
ns={};os.chdir('/tmp/dl');exec(src,ns)
with contextlib.redirect_stdout(io.StringIO()):
    sys.path.insert(0,'/tmp/fx');from t6 import *
L,G8,DL=ns['L'],ns['G8'],ns['DL'];T=len(D)
def ok8(c,nine):
    if c in DL: return bool(DL[c][1 if nine else 0])
    x=L.get(c);
    if x is None: return None
    return bool(x) if nine else ('9:' in x or c in G8)
rng=np.random.default_rng(0);W=np.zeros(U.shape,bool)
for nine in(False,True):
    v=[ok8(c,nine) for c in K];p=np.mean([q for q in v if q is not None]);a=np.array([q if q is not None else rng.random()<p for q in v]);r=(D[E]>=20240101)==nine;W[r]=a;print('9운' if nine else '8운','맞는 비율',round(p,2),'모르는 회사',sum(q is None for q in v))
S=sc(2,'hi250',1)
for n,w in(('운 안 봄',np.ones_like(W)),('운 맞는 것만',W),('운 안 맞는 것만',~W)):
    o=order(np.where(w,S,np.nan),120);z=ov(full(o,**X));print(n,eras(z));rep('  TOP5→M.5:ETF.5',lay(B['o']['TOP5'],.5*z[i5:]+.5*ze[i5:]));rep('  TOP5→M→ETF',lay(B['o']['TOP5'],z[i5:]))
