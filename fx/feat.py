import numpy as np,pandas as pd,gc
P=np.load('P.npz');D,K,N,Q,last=(P[x] for x in('D','K','N','Q','last'));o,h,l,c,a,m=(P[x].astype(np.float32) for x in('o','h','l','c','a','m'));T,NK=c.shape
pre=np.array([k[-1]!='0' or '스팩' in n for k,n in zip(K,N)]);cf=pd.DataFrame(c).ffill().to_numpy(np.float32);a=np.nan_to_num(a)
def R(x,n,f,mp=None): return getattr(pd.DataFrame(x).rolling(n,min_periods=mp or n),f)().to_numpy(np.float32)
def lag(x,n): r=np.full(x.shape,np.nan,np.float32);r[n:]=x[:-n];return r
am20=R(a,20,'mean');am60=R(a,60,'mean',40);am250=R(a,250,'mean',120);r1=cf/lag(cf,1)-1;r1=np.clip(r1,-.5,.5)
mf=pd.DataFrame(m).ffill().to_numpy(np.float32)
# 시장: 시총 가중 지수(코스피/코스닥/전체)
def idx(msk):
    w=np.where(np.isfinite(c)&np.isfinite(lag(c,1))&msk&~pre,lag(mf,1),0);return np.cumprod(1+np.nan_to_num(np.nansum(np.nan_to_num(w*r1),1)/np.maximum(np.nansum(w,1),1)))
IK,IQ=idx(Q=='KOSPI'),idx(Q=='KOSDAQ');F={}
fr=np.arange(0,T)  # 저장은 주마다
wk=pd.to_datetime(D.astype(str)).to_period('W-SUN');ends=np.flatnonzero(np.r_[wk[1:]!=wk[:-1],True]);print('주',len(ends))
def put(n,x): F[n]=x[ends].astype(np.float32)
for n in(5,20,60,120,250): put(f'r{n}',cf/lag(cf,n)-1)
put('r250_20',lag(cf,20)/lag(cf,250)-1)
hh=R(np.where(np.isnan(h),cf,h),250,'max',120);ll=R(np.where(np.isnan(l),cf,l),250,'min',120);put('hi250',cf/hh-1);put('lo250',cf/ll-1);put('hi60',cf/R(np.where(np.isnan(h),cf,h),60,'max',30)-1)
hh3=R(np.where(np.isnan(h),cf,h),750,'max',250);put('hi750',cf/hh3-1);del hh3,ll
for n in(20,60,120,200): x=R(cf,n,'mean');put(f'ma{n}',cf/x-1);put(f'sl{n}',x/lag(x,20)-1)
for n in(20,60,250): put(f'vol{n}',R(r1,n,'std',n*2//3))
put('max20',R(r1,20,'max'));put('min20',R(r1,20,'min'));put('tie15',R(cf,15,'max')/R(cf,15,'min')-1);put('tie60',R(cf,60,'max')/R(cf,60,'min')-1)
put('lm',np.log(mf));put('la',np.log(am20+1));put('to',np.log(am20/(mf*1e8)+1e-9));put('a20_60',am20/am60);put('a20_250',am20/am250);put('a5_60',R(a,5,'mean')/am60)
up=np.where(r1>0,a,0);put('upv',R(up,20,'sum')/(am20*20+1));put('upv60',R(up,60,'sum',40)/(am60*60+1));del up
d1=np.where(r1>0,r1,0);d2=np.where(r1<0,-r1,0);put('rsi14',R(d1,14,'mean')/(R(d1,14,'mean')+R(d2,14,'mean')+1e-9));put('clv',R((c-l)/(h-l+1e-9),10,'mean',5));put('upd',R((r1>0).astype(np.float32),60,'mean',40))
mk=np.where(Q=='KOSPI',1,0);I=np.where(mk[None]==1,IK[:,None],IQ[:,None]).astype(np.float32);ri=I/lag(I,1)-1
x=R(r1*ri,120,'mean',80)-R(r1,120,'mean',80)*R(ri,120,'mean',80);put('beta',x/R(ri,120,'var',80));put('rel60',cf/lag(cf,60)-I/lag(I,60));put('rel20',cf/lag(cf,20)-I/lag(I,20));put('mkt',np.broadcast_to(mk.astype(np.float32),c.shape))
# 추세의 매끈함: 60일 log가격의 R²
t=np.arange(90,dtype=np.float32);lp=np.log(np.maximum(cf,1e-6));cs=R(lp,90,'mean');cx=pd.DataFrame(lp*np.arange(T,dtype=np.float64)[:,None]).rolling(90).mean().to_numpy();cov=cx-cs*(np.arange(T)-44.5)[:,None];sl=cov/np.var(np.arange(90));v=R(lp,90,'var')*(89/90);put('sl90',sl.astype(np.float32));put('r2_90',(sl**2*np.var(np.arange(90))/np.maximum(v,1e-9)).astype(np.float32));del lp,cs,cx,cov,sl,v;gc.collect()
MK=np.zeros((len(ends),9),np.float32)
ok=~pre&np.isfinite(c);br=np.array([(cf[t][ok[t]]>R_).mean() if False else 0 for t,R_ in zip(ends,ends)])
m60=R(cf,60,'mean');m200=R(cf,200,'mean');b60=np.array([(cf[t][ok[t]]>m60[t][ok[t]]).mean() for t in range(T)]);b200=np.array([(cf[t][ok[t]]>m200[t][ok[t]]).mean() for t in range(T)])
def ser(x): return pd.Series(x)
sk,sq=ser(IK),ser(IQ)
for i,x in enumerate((sk/sk.rolling(200).mean()-1,sk/sk.rolling(60).mean()-1,sq/sq.rolling(200).mean()-1,sq/sq.rolling(60).mean()-1,sk.pct_change().rolling(20).std(),ser(b60),ser(b200),sk.pct_change(20),sq.pct_change(20))): MK[:,i]=x.to_numpy()[ends]
U=ok&(am20>=1e9);print('쓸 수 있는 종목 수(해마다)',{int(D[t]):int(U[t].sum()) for t in ends[::104]})
names=list(F);X=np.stack([F[n] for n in names],-1);np.savez('F.npz',X=X,names=names,ends=ends,MK=MK,U=U[ends],am=am20[ends]);np.savez('I.npz',IK=IK,IQ=IQ,b60=b60,b200=b200);print(X.shape)
