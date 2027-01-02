"""넓은 무작위 찾기. 2017-04~2022만 사용"""
import sys,time,pickle
from lab import *
import lab
sd=int(sys.argv[1]);mins=float(sys.argv[2]);rng=np.random.default_rng(sd)
w0,w1=np.searchsorted(D[E],20170401),np.searchsorted(D[E],20230101);SL=slice(w0-1,w1+1)
POS=['hi250','hi750','hi60','r250_20','r120','r60','dO','gOt','gO','dS','acc','dN','EY','OY','SP','BP','CP','ROE','GA','oA','OPM','r2_90','upd','clv','lm','upv','a20_250','sl60','ma60','rel60']
NEG=['vol250','vol60','to','lm','max20','r20','LEV','tie15','tie60','beta','la','r5']
pred=np.load('pred1.npy')
U0=U[SL];R={('+',n):rk(n)[SL] for n in POS};R.update({('-',n):1-rk(n)[SL] for n in NEG});R[('+','ML')]=np.where(U,pd.DataFrame(np.where(U,pred,np.nan)).rank(axis=1,pct=True),np.nan).astype(np.float32)[SL]
for k in R: R[k]=np.where(np.isfinite(R[k]),R[k],.4).astype(np.float32)   # 값이 없으면 조금 낮게
keys=list(R);lab._r.clear();ot=(feat('OY')[SL]>0);gr=(feat('dO')[SL]>0);h2=feat('hi250')[SL];r1=feat('r250')[SL]
GATE={'없음':np.ones_like(U0),'흑자':ot,'흑자+이익증가':ot&gr,'고점15%':h2>=-.15,'고점15%+흑자+증가':(h2>=-.15)&ot&gr,'1년+':r1>0,'고점25%+증가':(h2>=-.25)&gr}
n0=len(E)
def ordS(S,KT=120):
    o=np.argpartition(-S,KT,1)[:,:KT];v=np.take_along_axis(S,o,1);z=np.argsort(-v,1);o=np.take_along_axis(o,z,1);v=np.take_along_axis(v,z,1);oo=o.astype(np.int16);oo[~np.isfinite(v)]=-1
    r=np.full(S.shape,30000,np.int16);np.put_along_axis(r,o,np.arange(KT,dtype=np.int16)[None].repeat(len(S),0),1);r[~np.isfinite(S)]=30000
    A=np.full((n0,KT),-1,np.int16);A[SL]=oo;B=np.full((n0,S.shape[1]),30000,np.int16);B[SL]=r;return A,B
half=[(np.random.default_rng(100+i).random(N)<.5).astype(np.uint8) for i in range(6)]
def exits():
    return dict(slots=int(rng.choice([5,8,10,15])),hard=float(rng.choice([.07,.1,.15,.2,.99])),trail=float(rng.choice([0,0,.15,.2,.25,.3])),arm=float(rng.choice([0,.1,.2])),uma=int(rng.choice([0,0,60,120,200])),mx=int(rng.choice([0,0,0,60,120,250])),ns=int(rng.choice([0,0,30,60,100])),addw=float(rng.choice([0,0,0,.5,1])),cut=float(rng.choice([0,0,.25])),volw=int(rng.choice([0,0,1])),mk=str(rng.choice(list(MKT))),mexit=[None,None,None,'K200','Q200','K120','b60','K60'][rng.integers(8)])
out=[];t0=time.time();k=0
while time.time()-t0<mins*60:
    m=rng.integers(2,7);ks=[keys[i] for i in rng.choice(len(keys),m,False)];ws=rng.choice([.5,1,2],m);g=str(rng.choice(list(GATE)));am=int(rng.choice([10,10,30]))
    S=sum(w*R[q] for q,w in zip(ks,ws));S=np.where(U0&GATE[g]&(lab.F['am'][SL]>=am*1e8) if am>10 else U0&GATE[g],S,-np.inf).astype(np.float32);o=ordS(S)
    for _ in range(16):
        x=exits()
        if x['hard']==.99 and not x['ns'] and not x['uma'] and not x['mx'] and not x['trail']: x['ns']=60
        a=run(o,t1=20221231,**x);k+=1
        if a['c']<12 or a['m']<-45 or a['n']<30: continue
        h=[run(o,t1=20221231,skip=s,**x) for s in half];out.append(dict(f=list(zip([q[0]+q[1] for q in ks],ws.tolist())),g=g,am=am,x=x,**a,hc=np.median([z['c'] for z in h]),hm=np.median([z['m'] for z in h]),hmin=min(z['c'] for z in h),hw=np.median([z['w'] for z in h])))
    if k%3200<16: pickle.dump((k,out),open(f'S{sd}.pkl','wb'))
pickle.dump((k,out),open(f'S{sd}.pkl','wb'));print(k,len(out))
