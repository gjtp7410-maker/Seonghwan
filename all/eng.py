"""모든 방법을 같은 조건으로 재는 틀. 상장폐지 포함, 편도 0.15%, 거래대금 20일 평균 10억 이상"""
import sys,warnings,pickle,os;warnings.filterwarnings('ignore');sys.path[:0]=['/tmp/un','/tmp/mv']
import numpy as np,pandas as pd
Z=np.load('/tmp/cl/m.npz');D=Z['D'];K=Z['K'];N=Z['N'];C=Z['c'];O=Z['o'];H=Z['h'];L=Z['l'];A=Z['a'];RAW=Z['raw'];LAST=Z['last'];FIRST=Z['first'];T,NK=C.shape
FEE=.0015;PREF=np.array([k[-1]!='0' or '스팩' in n for k,n in zip(K,N)]);CF=pd.DataFrame(C).ffill().to_numpy()
def roll(a,n,f,mp=None): return getattr(pd.DataFrame(a).rolling(n,min_periods=mp),f)().to_numpy()
def ema(a,n): return pd.DataFrame(a).ewm(span=n,adjust=False,min_periods=n).mean().to_numpy()
def lag(a,n=1): r=np.full(a.shape,np.nan);r[n:]=a[:-n];return r
V=A/C;AM=roll(np.nan_to_num(A),20,'mean');OKU=(AM>=1e9)&~PREF&~np.isnan(C);PC=lag(CF);CH=C/PC-1
TR=np.maximum(H,PC)-np.minimum(L,PC);ATR=roll(TR,20,'mean')
UPLOCK=(O/PC-1>=.285);DNLOCK=(C/PC-1<=-.285)&(H==L)
from core import bars
ki=bars('KOSPI');kc=pd.Series(ki[4],index=ki[0].astype(int));UP=(kc>kc.rolling(200).mean()).reindex(D).ffill().fillna(False).to_numpy().astype(bool);KC=kc.reindex(D).ffill().to_numpy()
def run(j,g,px,stop,ex=None,tgt=None,trail=None,maxd=None,half=None,entry_day_stop=True):
    """g일에 px로 1만큼 산다. stop: 장중 손절, ex: 종가에 켜지면 다음 날 시가 매도, trail[t]: 종가 뒤 손절을 올릴 값,
    half=(며칠,비율): 며칠 뒤 이익이면 그만큼 팔고 손절을 산 값으로"""
    u=1/px;got=0.;pa=[];pend=False;ph=False;cl=False;done=False
    for t in range(g,T):
        c=C[t,j];o=O[t,j]
        if np.isnan(c):
            pa.append(got+u*CF[t,j]);
            if t>LAST[j]: cl=True;break
            continue
        lock=DNLOCK[t,j] or np.isnan(o)
        if pend and not lock: got+=u*o;u=0;pa.append(got);cl=True;break
        if ph and not lock: q=u*half[1];got+=q*o;u-=q;ph=False;done=True;stop=max(stop,px)
        if (t>g or entry_day_stop) and L[t,j]<=stop:
            if lock: pend=True
            else:
                p=stop if t==g else min(o,stop);got+=u*p;u=0;pa.append(got);cl=True;break
        if tgt and H[t,j]>=tgt and not lock: got+=u*(tgt if t==g else max(o,tgt));u=0;pa.append(got);cl=True;break
        pa.append(got+u*c)
        if t>=LAST[j] and LAST[j]<T-1: cl=True;break
        if ex is not None and ex[t]: pend=True
        if maxd and t-g+1>=maxd: pend=True
        if half and not done and t-g+1==half[0] and c>px: ph=True
        if trail is not None and trail[t]>stop: stop=trail[t]
    return np.array(pa),cl
def make(sig,px=None,stop=None,ex=None,tgt=None,trail=None,maxd=None,half=None,lim=None,eds=True,key=None,mn=0):
    """sig[t,j]: px가 없으면 t일 종가 신호 → 다음 날 시가 매수. px가 있으면 그날 그 값에 매수. stop(t,j,사는값)"""
    out=[]
    for j in np.flatnonzero(sig.any(0)):
        free=0;exj=ex[:,j] if ex is not None else None;tr=trail[:,j] if trail is not None else None
        for t in np.flatnonzero(sig[:,j]):
            g=t if px is not None else t+1
            if g<free or g>=T: continue
            p=px[t,j] if px is not None else O[g,j]
            if np.isnan(p) or p<=0 or UPLOCK[g,j]: continue
            if lim and p>lim(t,j): continue
            s=stop(t,j,p) if stop else 0
            if s>=p: continue
            pa,cl=run(j,g,p,s,exj,tgt(p) if tgt else None,tr,maxd,half,eds)
            free=g+len(pa);r=pa[-1]*(1-FEE)/(1+FEE)-1
            out.append(dict(k=K[j],j=j,g0=g,d=int(D[g]),pa=pa/1.0,cl=cl,r=r,rk1=(p-s)/p if s else .1,tv=AM[t,j],o=-(key[t,j] if key is not None else AM[t,j])))
    return out
def port(X,t0=20170417,t1=99999999,risk=.01,cap=.1,slots=10,key=lambda s:s['o'],minw=.02):
    G={};[G.setdefault(s['g0'],[]).append(s) for s in X];a=np.searchsorted(D,t0);b=min(np.searchsorted(D,t1,side='right'),T);cash=1.;P={};eq=[];W=[];use=[]
    for g in range(a,b):
        for k in list(P):
            m,s=P[k]
            if s['cl'] and g>=s['g0']+len(s['pa']): raise Exception
        if g in G:
            val=cash+sum(m*s['pa'][min(g-1-s['g0'],len(s['pa'])-1)] if g-1>=s['g0'] else m for m,s in P.values())
            for s in sorted(G[g],key=key):
                if s['k'] in P or len(P)>=slots: continue
                m=min(val*min(cap,risk/max(s['rk1'],.01)),cash)
                if m<val*minw: continue
                cash-=m;P[s['k']]=(m/(1+FEE),s)
        for k in list(P):
            m,s=P[k]
            if s['cl'] and g==s['g0']+len(s['pa'])-1: q=m*s['pa'][-1]*(1-FEE);cash+=q;W.append(q/(m*(1+FEE))-1);del P[k]
        v=sum(m*s['pa'][min(g-s['g0'],len(s['pa'])-1)] for m,s in P.values());eq.append(cash+v);use.append(v/(cash+v))
    for m,s in P.values(): W.append(s['pa'][min(g-s['g0'],len(s['pa'])-1)]-1)
    return np.array(eq),np.array(W),np.mean(use)
def num(r): e,W,u=r;return (e[-1]**(246/len(e))-1)*100,(e/np.maximum.accumulate(np.maximum(e,1))-1).min()*100,len(W),(W>0).mean()*100 if len(W) else 0
def line(nm,X,**k):
    if not X: print(nm,'신호 없음');return
    a,b,c=num(port(X,**k)),num(port(X,t1=20221231,**k)),num(port(X,t0=20230102,**k));v=np.array([s['r'] for s in X if s['d']>=20170417]);print(f"{nm:26s} 1년 {a[0]:+6.1f}% 하락 {a[1]:6.1f}% {a[2]:5d}번 이김 {a[3]:3.0f}% | ~22 {b[0]:+6.1f}% {b[1]:6.1f}% | 23~ {c[0]:+6.1f}% {c[1]:6.1f}% | 신호 {len(v):6d} 이김 {(v>0).mean()*100:.0f}% 평균 {v.mean()*100:+.2f}% 가운데 {np.median(v)*100:+.1f}%",flush=True)
