import numpy as np,pandas as pd,ctypes as ct
P=np.load('/tmp/fx/P.npz');D,K,N_,Q=(P[x] for x in('D','K','N','Q'));last=P['last'].astype(np.int32);O,H,L,C=(np.ascontiguousarray(P[x].astype(np.float32)) for x in 'ohlc');T,N=C.shape;CF=pd.DataFrame(C).ffill().to_numpy(np.float32).copy()
F=np.load('/tmp/fx/F.npz');E,U,X,nm=F['ends'].astype(np.int32),F['U'],F['X'],list(F['names']);Y_=np.load('/tmp/fx/X2.npz');X2,nm2=Y_['X'],list(Y_['names']);I=np.load('/tmp/fx/I.npz');IK,IQ,b60,b200=(I[x] for x in('IK','IQ','b60','b200'))
MA={0:CF}
def ma(n):
    if n not in MA: MA[n]=np.ascontiguousarray(pd.DataFrame(CF).rolling(n).mean().to_numpy(np.float32))
    return MA[n]
def feat(n): return X[:,:,nm.index(n)] if n in nm else X2[:,:,nm2.index(n)]
_r={}
def rk(n,dec=0):
    if n not in _r: _r[n]=pd.DataFrame(np.where(U&np.isfinite(feat(n)),feat(n),np.nan)).rank(axis=1,pct=True).to_numpy(np.float32)
    return _r[n]
sm=lambda x,n:pd.Series(x).rolling(n).mean().to_numpy()
MKT={'항상':np.ones(T,np.uint8),'K200':(IK>sm(IK,200)).astype(np.uint8),'K60':(IK>sm(IK,60)).astype(np.uint8),'Q200':(IQ>sm(IQ,200)).astype(np.uint8),'K120':(IK>sm(IK,120)).astype(np.uint8),'b60':(b60>=.4).astype(np.uint8),'KQ60':((IK>sm(IK,60))|(IQ>sm(IQ,60))).astype(np.uint8)}
V20=np.ascontiguousarray(X[:,:,nm.index('vol60')]);lib=ct.CDLL('/tmp/fx/simb.so').sim;lib.restype=ct.c_int;p_=lambda x:x.ctypes.data_as(ct.c_void_p);KT=60
def order(S,KT=KT):
    """S: 주×종목 점수(NaN=자격 없음, 클수록 좋음)"""
    Z=np.where(np.isfinite(S),-S,np.inf);o=np.argsort(Z,1,kind='stable');r=np.empty(S.shape,np.int16);np.put_along_axis(r,o,np.arange(S.shape[1],dtype=np.int16)[None].repeat(len(S),0),1);r[~np.isfinite(S)]=30000;oo=o[:,:KT].astype(np.int16).copy();oo[~np.isfinite(np.take_along_axis(Z,o[:,:KT],1))]=-1;return np.ascontiguousarray(oo),np.ascontiguousarray(r)
def run(o,slots=10,ns=0,hard=.10,trail=0,arm=0,uma=0,mx=0,fee=.0015,addat=.2,addw=0,hst=.5,cut=0,volw=0,soft=0,mk='항상',mexit=None,t0=20170417,t1=99999999,skip=None,full=False):
    a,b=np.searchsorted(D,t0),np.searchsorted(D,t1,side='right');q=np.array([slots,ns,hard,trail,arm,int(uma>0),mx,fee,addat,addw,hst,cut,volw,soft],float);eq=np.ones(2*T);out=np.zeros(5);tr=np.zeros((20000,4));M=MKT[mk] if isinstance(mk,str) else mk;me=None if mexit is None else (1-MKT[mexit]).astype(np.uint8)
    k=lib(T,N,p_(O),p_(H),p_(L),p_(C),p_(CF),p_(ma(uma)),p_(last),len(E),p_(E),o[0].shape[1],p_(o[0]),p_(o[1]),p_(M),None if me is None else p_(me),p_(V20),int(a),int(b),p_(q),None if skip is None else p_(skip),p_(eq),p_(out),p_(tr),20000)
    c=(max(out[0],1e-9)**(246/(b-a))-1)*100;r=dict(c=c,m=out[1]*100,n=int(out[2]),w=out[3]/max(out[2],1)*100,u=out[4]*100)
    if full: r.update(eq=eq[:b-a],cash=eq[T:T+b-a],tr=tr[:k],d=D[a:b])
    return r
f=lambda r:f"{r['c']:+6.1f}/{r['m']:6.1f} {r['n']:4d}번 {r['w']:3.0f}% 투입{r['u']:3.0f}"
