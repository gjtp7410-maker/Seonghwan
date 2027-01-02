from eng import *
S={};ma=lambda n:roll(C,n,'mean');M5,M10,M20,M21,M50,M150,M200=map(ma,(5,10,20,21,50,150,200))
Vr=V/lag(roll(V,50,'mean',30));R=lambda n:C/lag(CF,n)-1
H252=lag(roll(H,250,'max',200));L10=roll(L,10,'min');NXT=lambda a:a
# 윌리엄스 단순형: 손절 없이 다음 날 시가 매도
RK=(-np.where(lag(OKU.astype(float))>0,lag(A),0)).argsort(1).argsort(1);rg=lag(H-L);tr=O+.5*rg;sig=(RK<30)&(lag(OKU.astype(float))>0)&(H>=tr)&(rg>0)&(tr<PC*1.295)
X=[]
for t,j in zip(*np.nonzero(sig)):
    if t+1>=T or np.isnan(O[t+1,j]): continue
    pa=np.array([C[t,j]/tr[t,j],O[t+1,j]/tr[t,j]]);X.append(dict(k=K[j],j=j,g0=t,d=int(D[t]),pa=pa,cl=True,r=pa[-1]*(1-FEE)/(1+FEE)-1,rk1=.1,tv=AM[t,j],o=RK[t,j]))
S['윌리엄스 0.5 손절 없이']=X
# 쿨라매기
def pct(a):
    b=np.where(OKU,a,np.nan);return pd.DataFrame(b).rank(axis=1,pct=True).to_numpy()
P1,P3,P6=pct(R(21)),pct(R(63)),pct(R(126));STR=np.nanmax(np.stack([P1,P3,P6]),0);STRb=roll(lag(STR),20,'max',5)
def base(n0,n1):
    """n0~n1일 쉬는 구간: 구간 고점이 n0일 전보다 앞에 있고, 그 고점을 오늘 종가가 넘음"""
    top=lag(roll(H,n1,'max'));rec=lag(roll(H,n0-1,'max'));return top,(rec<top)
def qul(top_pct=.98,n0=10,n1=40,rise=.3,half=(4,.5),tight=True,ext=10):
    top,rest=base(n0,n1);lowb=lag(roll(L,n0,'min'));prev=lag(roll(L,63,'min'),n0);up=top/prev-1
    w1=lag(roll(H,10,'max')/roll(L,10,'min'));w2=lag(roll(H,10,'max')/roll(L,10,'min'),11);l1=lag(roll(L,5,'min'));l2=lag(roll(L,5,'min'),6)
    s=OKU&(STRb>=top_pct)&rest&(C>top)&(lag(C)<=top)&(up>=rise)&(lag(C)>lag(M20))&(lag(M10)>lag(M20))
    if tight: s&=(w1<w2)&(l1>=l2)
    exm={10:M10,20:M20}[ext]
    return make(s,stop=lambda t,j,p:L[t,j] if (p-L[t,j])<=1*ATR[t,j]*1.0000001+0 or True else 0,ex=C<exm,half=half,lim=lambda t,j:L[t,j]+1.5*ATR[t,j])
S['쿨라매기']=qul();S['쿨라매기 상위 5%']=qul(.95);S['쿨라매기 모양 느슨']=qul(.98,tight=False);S['쿨라매기 20일선']=qul(ext=20)
# 다바스: 52주 신고가 근처 박스
def darvas(volx=1.5,sl=.05,nd=3):
    out=[]
    for j in np.flatnonzero(OKU.any(0)):
        h,l,c,o=H[:,j],L[:,j],C[:,j],O[:,j];top=bot=np.nan;tt=-1;st=0;t=0;pos=None;trail=np.zeros(T);boxes=[]
        # 박스 만들기: 52주 신고가가 3일 동안 안 깨지면 천장, 그 뒤 저점이 3일 동안 안 깨지면 바닥
        for t in range(1,T):
            if np.isnan(c[t]): continue
            if st==0:
                if h[t]>=np.nan_to_num(H252[t,j],nan=1e18): tt,top,st=t,h[t],1
            elif st==1:
                if h[t]>top: tt,top=t,h[t]
                elif t-tt>=nd: st=2;bot,bt=np.nanmin(l[tt+1:t+1]),t
            elif st==2:
                if h[t]>top: tt,top,st=t,h[t],1
                elif l[t]<bot: bot,bt=l[t],t
                elif t-bt>=nd: st=3;boxes.append((t,top,bot))
            elif st==3:
                if c[t]>top:
                    boxes.append((t,top,'B'));tt,top,st=t,h[t],1
                elif l[t]<bot: st=0
        for a in boxes:
            if a[2]!='B': trail[a[0]]=a[2]
        free=0
        for a in boxes:
            t=a[0]
            if a[2]!='B' or t<free or t+1>=T or not OKU[t,j] or not Vr[t,j]>=volx: continue
            p=o[t+1]
            if np.isnan(p) or UPLOCK[t+1,j]: continue
            s=min(a[1]*.99,p*(1-.02)) if sl is None else p*(1-sl)
            pa,cl=run(j,t+1,p,s,None,None,trail);free=t+1+len(pa);out.append(dict(k=K[j],j=j,g0=t+1,d=int(D[t+1]),pa=pa,cl=cl,r=pa[-1]*(1-FEE)/(1+FEE)-1,rk1=(p-s)/p,tv=AM[t,j],o=-AM[t,j]))
    return out
S['다바스']=darvas();S['다바스 거래량 안 봄']=darvas(0)
# 볼린저
mid=M20;sd=pd.DataFrame(C).rolling(20).std(ddof=0).to_numpy();ub,lb=mid+2*sd,mid-2*sd;bw=(ub-lb)/mid;pb=(C-lb)/(ub-lb);mn=roll(bw,126,'min');sq=roll((bw<=mn*1.0001).astype(float),5,'max')>0
s=OKU&sq&(C>ub)&~(lag(C)>lag(ub));Lr=roll(L,10,'min')
S['볼린저 스퀴즈(중간선 매도)']=make(s,stop=lambda t,j,p:Lr[t,j],ex=C<mid);S['볼린저 스퀴즈(아래띠 매도)']=make(s,stop=lambda t,j,p:Lr[t,j],ex=C<lb)
tp=(H+L+C)/3;mf=tp*V;d=tp-lag(tp);pos=roll(np.where(d>0,mf,0),10,'sum');neg=roll(np.where(d<0,mf,0),10,'sum');MFI=100-100/(1+pos/np.where(neg>0,neg,1e-9))
t1=(pb>.8)&(MFI>80);s=OKU&t1&~(np.nan_to_num(lag(t1.astype(float)))>0);S['볼린저 추세(중간선 매도)']=make(s,stop=lambda t,j,p:Lr[t,j],ex=C<mid);S['볼린저 추세(아래띠 매도)']=make(s,stop=lambda t,j,p:Lr[t,j],ex=C<lb)
pbl=(L-lb)/(ub-lb);first=roll(lag(L,10),30,'min');fp=roll(lag(np.where(pbl<0,1.,0.),10),30,'max')>0
l5=roll(L,10,'min');in5=roll(pbl,10,'min')>0;mfl=roll(MFI,10,'min');mff=roll(lag(MFI,10),30,'min');s=OKU&fp&in5&(l5<=first*1.03)&(l5>=first*.93)&(mfl>mff)&(C/PC-1>=.03)&(Vr>1)
S['볼린저 W바닥']=make(s,stop=lambda t,j,p:l5[t,j],ex=None,tgt=None,trail=None,maxd=None) if False else make(s,stop=lambda t,j,p:l5[t,j],ex=(C<mid)&(lag(C)>=lag(mid)));S['볼린저 W바닥(윗띠 매도)']=make(s,stop=lambda t,j,p:l5[t,j],ex=C>ub)
# 세이코타
E15,E150=ema(C,15),ema(C,150);up=E15>E150;s=OKU&up&~(lag(up.astype(float))>0)&~np.isnan(lag(E150));S['세이코타 15·150선']=make(s,ex=~up)
h50=lag(roll(H,250,'max'));l50=lag(roll(L,125,'min'));s=OKU&(C>h50)&~(lag(C)>lag(h50));S['세이코타 50주 최고가']=make(s,stop=lambda t,j,p:max(Lr[t,j],p*.8),ex=C<l50)
# 잰저: 52주 신고가 + 거래량 + 비싼 주식 + 5% 안
top,rest=base(20,250);s=OKU&rest&(C>top)&(lag(C)<=top)&(Vr>=2)
def zan(s,price,volx): return make(s&(RAW>=price)&(Vr>=volx),stop=lambda t,j,p:top[t,j]*.97 if p>top[t,j]*.97 else 0,ex=C<M21,lim=lambda t,j:top[t,j]*1.05)
S['잰저']=zan(s,20000,2);S['잰저 값 안 봄']=zan(s,0,2);S['잰저 거래량 3배']=zan(s,20000,3)
# 오닐
kt=np.nansum(np.where(PREF,0,np.nan_to_num(A)),1);kd=np.r_[0,KC[1:]/KC[:-1]-1];dist=(kd<=-.002)&(kt>np.r_[1e99,kt[:-1]]);DC=pd.Series(dist.astype(float)).rolling(25).sum().to_numpy()
top,rest=base(35,250);dep=lag(roll(L,35,'min'))/top;s=OKU&rest&(C>top)&(lag(C)<=top)&(Vr>=1.4)&(dep>=.65)&(dep<=.9)&(P6>=.8)
def oneil(s,mk=True):
    s=s&(DC<5)[:,None] if mk else s;out=[]
    for x in make(s,stop=lambda t,j,p:p*.92,lim=lambda t,j:top[t,j]*1.05):  # 사는 자리만 얻고 파는 규칙은 따로
        g,j=x['g0'],x['j'];p=O[g,j];hold=False;pa=[];cl=False;pend=False
        for t in range(g,T):
            c=C[t,j]
            if np.isnan(c): pa.append(CF[t,j]/p);continue
            if pend and not np.isnan(O[t,j]) and not DNLOCK[t,j]: pa.append(O[t,j]/p);cl=True;break
            if L[t,j]<=p*.92 and not DNLOCK[t,j]: pa.append((p*.92 if t==g else min(O[t,j],p*.92))/p);cl=True;break
            n=t-g+1
            if H[t,j]>=p*1.2 and not hold:
                if n<=15: hold=True
                else: pa.append(max(O[t,j],p*1.2)/p);cl=True;break
            pa.append(c/p)
            if t>=LAST[j] and LAST[j]<T-1: cl=True;break
            if hold and n>=40 and c<M50[t,j]: pend=True
        pa=np.array(pa);x.update(pa=pa,cl=cl,r=pa[-1]*(1-FEE)/(1+FEE)-1,rk1=.08);out.append(x)
    return out
S['오닐']=oneil(s);S['오닐 시장 안 봄']=oneil(s,False)
# 슈워츠(내가 줄인 형태)
E10=ema(C,10);up=C>E10;s=OKU&up&~(lag(up.astype(float))>0)&~np.isnan(lag(E10));S['슈워츠 10일선 위']=make(s,stop=lambda t,j,p:p*.95,ex=~up)
pickle.dump(S,open('m2.pkl','wb'))
if __name__=='__main__':
    for n,X in S.items(): line(n,X,risk=.01 if '0.5' not in n and '15·150' not in n else 9,cap=.2 if '0.5' not in n else .1,slots=10)
