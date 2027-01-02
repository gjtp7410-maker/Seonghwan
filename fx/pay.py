import numpy as np,pandas as pd,ctypes as ct
P=np.load('P.npz');D,last=P['D'],P['last'].astype(np.int32);o,h,l,c=(np.ascontiguousarray(P[x].astype(np.float32)) for x in 'ohlc');T,N=c.shape;cf=pd.DataFrame(c).ffill().to_numpy(np.float32).copy()
F=np.load('F.npz');E,U=F['ends'],F['U'];w,k=np.nonzero(U&(D[E]>=20060101)[:,None]);wi=E[w].astype(np.int32);ki=k.astype(np.int32);lib=ct.CDLL('./pay.so').pay;p_=lambda x:x.ctypes.data_as(ct.c_void_p)
ma={n:np.ascontiguousarray(pd.DataFrame(cf).rolling(n).mean().to_numpy(np.float32)) for n in(60,120)}
# 손절, 추적, 추적 시작, 이평 이탈, 최대 일수
S={'s10_ma120':(.10,0,0,1,500,120),'s10_ma60':(.10,0,0,1,500,60),'s15_tr25':(.15,.25,0,0,500,60),'s10_tr20':(.10,.20,0,0,500,60),'s10_h60':(.10,0,0,0,60,60),'s20_h120':(.20,0,0,0,120,60),'s10_tr30_arm20':(.10,.30,.2,0,500,60)}
R={}
for n,s in S.items():
    r=np.zeros(len(wi),np.float32);d=np.zeros(len(wi),np.int32);a=np.array(list(s[:5])+[.0015],float);lib(T,N,*(p_(x) for x in(o,h,l,c,cf,ma[s[5]],last)),ct.c_int(len(wi)),p_(wi),p_(ki),p_(a),p_(r),p_(d));R[n]=r;R[n+'_d']=d
    y=D[wi]//10000;z=np.isfinite(r);print(f"{n:16s} 평균 {r[z].mean()*100:+.2f}% 이김 {(r[z]>0).mean()*100:.0f}% 일수 {np.abs(d[z]).mean():.0f}",'해마다',{int(q):round(float(r[z&(y==q)].mean()*100),1) for q in range(2006,2027)})
np.savez('pay.npz',w=w,k=k,**R)
