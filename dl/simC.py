import sys,pickle,json,warnings;warnings.filterwarnings('ignore');sys.path[:0]=['/home/claude/seonghwan','/tmp/un']
import numpy as np,pandas as pd,ctypes as ct
import mine;from indicators import supertrend
import sigB
from sigB import load
R=pickle.load(open('/tmp/dl/RC.pkl','rb'));Z=np.load('/tmp/cl/m.npz');D=Z['D'];K_=Z['K'];N_=dict(zip(K_,Z['N']));LAST=dict(zip(K_,Z['last']));T=len(D)
j=json.load(open('/tmp/kr2.json'));RW=pd.DataFrame(j['data'],columns=j['columns']);RW['티커']=RW['티커'].astype(str);TM=json.load(open('/tmp/themes_map.json'))
L=dict(zip(RW['티커'],mine.luck(RW,TM).fillna('')));G8=set(json.load(open('/tmp/st/gua.json'))['g8'])
DL=json.load(open('/tmp/dl/dluck.json')) if __import__('os').path.exists('/tmp/dl/dluck.json') else {}
def lucky(c,day):
    if c in DL: a,b=DL[c];return bool(a if day<20240101 else b)
    x=L.get(c,'');return ('9:' in x or c in G8) if day<20240101 else bool(x)
CS=sorted(c for c in R if R[c]);IX={c:i for i,c in enumerate(CS)};n=len(CS)
f='/tmp/dl/matC.pkl'
def mats():
    O=np.zeros((T,n),np.float32);C=O.copy();M=np.zeros((T,n));B=np.zeros((T,n),np.uint64)
    for i,c in enumerate(CS):
        d,mc,hal=load(c);key=d.index.strftime('%Y%m%d').astype(int).to_numpy();r=np.searchsorted(key,D,side='right')-1;ok=r>=0
        cl=d.close.to_numpy();o=np.where(hal,0,d.open.to_numpy());st=supertrend(*(d[x].to_numpy() for x in('high','low','close')))[0]
        w=d.groupby(d.index.to_period('W-SUN')).agg(high=('high','max'),low=('low','min'),close=('close','last'));w.index=[x.start_time for x in w.index]
        ws=mine.week_sell(w,d.index);ma=d.close.rolling(120).mean().to_numpy()
        same=ok&(key[np.maximum(r,0)]==D)
        C[:,i]=np.where(ok,cl[np.maximum(r,0)],0);O[:,i]=np.where(same,o[np.maximum(r,0)],0);M[:,i]=np.where(ok,np.nan_to_num(ma[np.maximum(r,0)]),0)
        b=((st!=1).astype(np.uint64)<<np.uint64(60))|(ws.astype(np.uint64)<<np.uint64(61));B[:,i]=np.where(ok,b[np.maximum(r,0)],0)
        e=LAST[c]
        if e<T-1: O[e+1:,i]=C[e,i];C[e+1:,i]=C[e,i];M[e:,i]=1e18;B[e:,i]|=np.uint64(3)<<np.uint64(60)
    return O,C,M,B
try: O,C,M,B=pickle.load(open(f,'rb')); assert O.shape==(T,n)
except Exception: O,C,M,B=mats();pickle.dump((O,C,M,B),open(f,'wb'))
JL=ct.CDLL('/tmp/st/js.so').sim;JL.restype=ct.c_int;p_=lambda x:x.ctypes.data_as(ct.c_void_p)
DEF=dict(hard=.10,soft=.04,hs=.5,u120=1,add=1,cuts=1,mX=0,kX=0);S6=dict(DEF,u120=0,mX=1<<61,kX=1);MD={'TOP5':(2,DEF),'보조1':(3,DEF),'보조2':(4,S6)}
P_={int(x):i for i,x in enumerate(D)}
def sig(m,use=lambda c,day:lucky(c,day),keep=None):
    a=[]
    for c in CS:
        if keep is not None and not keep(c): continue
        y={P_[q[0]]:q[1] for q in R[c] if q[m]}
        # 어제는 조건(운 포함)을 못 채웠고 오늘 처음 채운 날
        on={t:rs for t,rs in y.items() if use(c,int(D[t]))}
        a+=[(t,-rs,IX[c]) for t,rs in on.items() if t-1 not in on]
    a.sort();return a
def run(a,s,t0=20170417,t1=99999999):
    es=np.zeros(T+1,np.int32);es[1:]=np.cumsum(np.bincount([x[0] for x in a],minlength=T));ej=np.array([x[2] for x in a],np.int32);pr=np.array([s['hard'],s['soft'],s['hs'],s['u120'],s['add'],s['cuts'],-9.,1.,.0015,1,s['kX']],float);o=np.zeros(3);eq=np.ones(T);tr=np.zeros((3000,4))
    i,b=np.searchsorted(D,t0),np.searchsorted(D,t1,side='right');k=JL(T,n,p_(O),p_(C),p_(M),p_(B),p_(es),p_(ej),int(i),int(b),ct.c_ulonglong(1<<60),ct.c_ulonglong(s['mX']),p_(pr),p_(eq),p_(o),p_(tr))
    return dict(c=(max(o[0],1e-9)**(246/(b-i))-1)*100,m=o[1]*100,n=k,w=int(o[2]),eq=eq[i:b],tr=tr[:k])
def show(nm,m,s,**q):
    a=sig(m,**q);r=run(a,s);x,y=run(a,s,t1=20221231),run(a,s,t0=20230102);rng=np.random.default_rng(3);h=[]
    for _ in range(40): z=rng.random(n)<.5;u=run([e for e in a if z[e[2]]],s);h.append((u['c'],u['m']))
    t=r['tr'];top=set(t[np.argsort(-t[:,3])[:3],0].astype(int));e3=run([e for e in a if e[2] not in top],s)['c'];print(f"{nm:22s} 연 {r['c']:+5.1f} 하락 {r['m']:6.1f} {r['n']:3d}번 중 {r['w']}번({r['w']/max(r['n'],1)*100:.0f}%) | ~22 {x['c']:+.1f}/{x['m']:.0f} 23~ {y['c']:+.1f}/{y['m']:.0f} | 절반 {np.median(h,0).round(1)} 상3빼 {e3:+.1f} 6달 {(r['eq'][-1]/r['eq'][-124]-1)*100:+.0f} 신호 {len(a)}",flush=True);return r
