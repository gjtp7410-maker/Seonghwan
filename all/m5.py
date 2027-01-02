from eng import *
S={};ma=lambda n:roll(C,n,'mean');M10,M20,M50,M200=map(ma,(10,20,50,200))
AV50=lag(roll(V,50,'mean',30));Vr=V/AV50;UPM=UP[:,None]
# 거래량 상위 2%는 한국에선 값싼 주식이 늘 차지 → 거래대금으로도 같이 본다
def rk(a): return pd.DataFrame(np.where(OKU|(AM>=1e9),a,np.nan)).rank(axis=1,pct=True).to_numpy()
def rkall(a): return pd.DataFrame(np.where(PREF[None,:],np.nan,a)).rank(axis=1,pct=True).to_numpy()
LIQ=lag(AM)>=3e8;okn=(~PREF[None,:])&~np.isnan(C)&(A>=1e9)&LIQ
RV,RA=rkall(V),rkall(A);gap=O/PC-1;pos=(C-L)/np.where(H>L,H-L,np.nan)
def ep9(R,tr=5):
    top=R>=.98;rare=lag(roll(top.astype(float),50,'sum',30))<=tr
    return okn&top&rare&(gap<.05)&(CH>0)&(pos>=.5)&(Vr>=3)
half=lambda t,j,p:(H[t,j]+L[t,j])/2;low=lambda t,j,p:L[t,j]
e1,e2=ep9(RV),ep9(RA)
for nm,e in (('거래량',e1),('거래대금',e2)):
    S[f'본데 EP9M {nm} 20일']=make(e,stop=low,maxd=20)
    S[f'본데 EP9M {nm} 5일']=make(e,stop=low,maxd=5)
# EP 갭: 갭 10%+, 6달 동안 잠잠, 그날 시가 매수는 거래량을 미리 못 보니 다음 날 시가
neg=(lag(CF)/lag(CF,126)-1<.1)
e=okn&neg&(gap>=.1)&(gap<.285)&(Vr>=3)&(C>=O)
S['본데 EP 갭 20일(다음날)']=make(e,stop=low,maxd=20)
s=(~PREF[None,:])&LIQ&(lag(AM)>=1e9)&neg&(gap>=.1)&(gap<.285)
S['본데 EP 갭 시가 매수']=make(s,px=O,stop=lambda t,j,p:p*.92,maxd=20)
# 지연 EP
rng=(H-L)/C;tight=(np.abs(CH)<.02)&(rng<roll(rng,20,'mean'))
had=lag(roll((e2|e).astype(float),20,'max',5),3)>0
hi5=lag(roll(H,5,'max'));pull=lag(roll(C,5,'max'))<lag(roll(H,20,'max'))
tg=lag(roll(tight.astype(float),4,'sum',2))>=2
s=okn&had&tg&pull&(C>hi5)&(CH>=.02)&(pos>=.6)&(lag(C)>lag(M20))
S['본데 지연EP']=make(s,stop=low,maxd=20)
# 모멘텀 버스트
def burst(n0=3,n1=9,leg=.15):
    top=lag(roll(H,n1,'max'));prev=lag(roll(L,20,'min'),n0);up=top/prev-1
    rest=lag(roll(H,n0-1,'max'))<top
    return okn&(up>=leg)&rest&tg&(CH>=.04)&(V>lag(V))&(pos>=.7)&(C>lag(M20))&(lag(C)>=top*.88)
b=burst()
S['본데 버스트 3일']=make(b,stop=low,maxd=3)
S['본데 버스트 5일']=make(b,stop=low,maxd=5)
S['본데 버스트 5일(장 좋을때)']=make(b&UPM,stop=low,maxd=5)
# 반전: 큰 회사(거래대금 상위 100)
RKA=(-np.where(okn,lag(AM),0)).argsort(1).argsort(1)
rv=okn&(RKA<100)&(lag(C)>lag(M200))&(lag(CF)/lag(CF,5)-1<-.05)&(L<lag(roll(L,5,'min')))&(pos>=.7)&(C>O)
S['본데 반전(종가)']=make(rv,px=C,stop=None,maxd=4)
# 리버모어: 60일 고점에 3번 이상 닿고(2% 안, 서로 5일 이상 떨어져) 종가로 뚫음
P60=lag(roll(H,60,'max'));near=(H>=.98*P60)
def touches():
    out=np.zeros(C.shape)
    for j in np.flatnonzero(OKU.any(0)):
        h=H[:,j];p=P60[:,j]
        for t in np.flatnonzero((C[:,j]>p)&OKU[:,j]):
            w=np.flatnonzero(h[max(0,t-60):t]>=.97*p[t]);n=0;last=-99
            for x in w:
                if x-last>=5: n+=1;last=x
            out[t,j]=n
    return out
TC=touches();lv=OKU&(C>P60)&(TC>=3)
exl=np.zeros(C.shape,bool)
def liv(s,pyr=False,mk=True,tr=M50):
    s=s&UPM if mk else s;out=[]
    for j in np.flatnonzero(s.any(0)):
        free=0
        for t in np.flatnonzero(s[:,j]):
            g=t+1
            if g<free or g>=T: continue
            p=O[g,j];lv0=P60[t,j]
            if np.isnan(p) or UPLOCK[g,j] or p<lv0: continue
            ex=(C[:,j]<lv0)|(C[:,j]<tr[:,j])
            pa,cl=run(j,g,p,0,ex);free=g+len(pa)
            out.append(dict(k=K[j],j=j,g0=g,d=int(D[g]),pa=pa,cl=cl,r=pa[-1]*(1-FEE)/(1+FEE)-1,rk1=max((p-lv0)/p,.03),tv=AM[t,j],o=-R120[t,j]))
    return out
R120=np.nan_to_num(C/lag(CF,120)-1)
S['리버모어 피벗']=liv(lv);S['리버모어 피벗 200일선']=liv(lv,tr=M200);S['리버모어 장 안 봄']=liv(lv,mk=False)
pickle.dump(S,open('m5.pkl','wb'))
if __name__=='__main__':
    for n,X in S.items(): line(n,X,risk=.01,cap=.2,slots=10)
    # T2108
    M40=ma(40);B=np.nanmean(np.where(OKU,(C>M40).astype(float),np.nan),1)*100;a=np.searchsorted(D,20110101)
    print('40일선 위 비율 20 아래 날',(B[a:]<20).sum(),'10 아래',(B[a:]<10).sum())
    for th in (20,10):
        fd=[t for t in range(a,T-1) if B[t]<th and B[t-1]>=th]
        for h in (5,20,60):
            r=np.array([KC[min(t+h,T-1)]/KC[t]-1 for t in fd if t+h<T]);al=KC[a+h:]/KC[a:-h]-1;print(f'T2108<{th} {h}일 뒤 코스피 {len(r)}번 이김 {(r>0).mean()*100:.0f}% 평균 {r.mean()*100:+.1f}% | 아무 날 이김 {(al>0).mean()*100:.0f}% {al.mean()*100:+.1f}%')
    # 존스: 코스피 200일선 위만
    t0=np.searchsorted(D,20170417);r=np.r_[0,KC[1:]/KC[:-1]-1];u=UP.astype(float);h=np.r_[0,u[:-1]];n=np.abs(np.diff(np.r_[0,h]));e=np.cumprod(1+h[t0:]*r[t0:]-n[t0:]*FEE);b=np.cumprod(1+r[t0:])
    for nm,x in (('코스피 200일선 위만',e),('코스피 그냥',b)): print(nm,f"{(x[-1]**(246/len(x))-1)*100:+.1f}% 하락 {(x/np.maximum.accumulate(x)-1).min()*100:.1f}%")
