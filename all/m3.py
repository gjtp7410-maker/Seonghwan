from eng import *;from luckset import SETS
S={};d=C-PC;up=pd.DataFrame(np.where(d>0,d,0.)).where(~np.isnan(C));dn=pd.DataFrame(np.where(d<0,-d,0.)).where(~np.isnan(C))
RSI=100-100/(1+(up.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/dn.ewm(alpha=1/14,adjust=False,min_periods=14).mean()).to_numpy())
mac=ema(C,12)-ema(C,26);sg=pd.DataFrame(mac).ewm(span=9,adjust=False,min_periods=9).mean().to_numpy();x=mac>sg;gc=x&(np.nan_to_num(lag(x.astype(float)),nan=1)==0);dc=~x
low=roll(RSI,20,'min')<30;s=OKU&gc&low
S['시게루(손절 없음)']=make(s,ex=RSI>70);S['시게루(-10% 손절)']=make(s,stop=lambda t,j,p:p*.9,ex=RSI>70);S['시게루(MACD 꺾이면 매도)']=make(s,ex=(RSI>70)|dc)
s2=OKU&(RSI<30)&(np.nan_to_num(lag(RSI),nan=0)>=30);S['RSI 30 아래 바로 매수']=make(s2,ex=RSI>70)
M25=roll(C,25,'mean');q=C/M25
for z in(.7,.75,.8): s=OKU&(q<=z);S[f'25일선 {z:.0%} 아래, 20일 보유']=make(s,maxd=20,key=-q)
pickle.dump(S,open('m3.pkl','wb'));W=SETS['흥+흉 다'];ok=lambda x:x['k'] in W[0 if x['d']<20240101 else 1]
for n,X in S.items():
    for c,sl in((.1,10),(.2,5)): line(n+f' {sl}종목',X,risk=9,cap=c,slots=sl)
    line('  운 업종만',[x for x in X if ok(x)],risk=9,cap=.1)
# 순위로 사는 방법: 달마다 상위 n종목으로 바꿈
mo=(D//100);ends=[t for t in range(T-1) if mo[t]!=mo[t+1] and D[t]>=20170401]
H52=roll(H,250,'max',200);SC={'52주 고가 가까운 순':C/H52,'12달 상승률(최근 1달 빼고)':lag(CF,21)/lag(CF,250),'6달 상승률(최근 1달 빼고)':lag(CF,21)/lag(CF,126)}
SC['고가+12달 함께']=sum(pd.DataFrame(np.where(OKU,a,np.nan)).rank(axis=1,pct=True).to_numpy() for a in(SC['52주 고가 가까운 순'],SC['12달 상승률(최근 1달 빼고)']))
LKM=[np.isin(K,list(w)) for w in W];CAPM=Z['m']
def rank(sc,n=10,luck=False,idx=False,big=None,t0=20170417,t1=99999999,rnd=None,sub=None):
    cash=1.;P={};eq=[];tr=[];pend=None;E=set(ends);a=np.searchsorted(D,t0);b=np.searchsorted(D,t1,side='right')
    for t in range(a-25,b):
        if pend is not None and t>=a:
            left=[]
            for j in list(P):
                if j not in pend:
                    if np.isnan(O[t,j]) or DNLOCK[t,j]: left.append(j);continue
                    u,c=P.pop(j);cash+=u*O[t,j]*(1-FEE);tr.append(u*O[t,j]*(1-FEE)/c-1)
            V=cash+sum(u*CF[t-1,j] for j,(u,c) in P.items())
            for j in pend:
                if j not in P and not np.isnan(O[t,j]) and not UPLOCK[t,j] and len(P)<n:
                    m=min(V/n,cash)
                    if m>V/n*.3: cash-=m;P[j]=(m*(1-FEE)/O[t,j],m)
            pend=pend if left else None
        for j in list(P):
            if t>=LAST[j] and LAST[j]<T-1: u,c=P.pop(j);cash+=u*CF[t,j]*(1-FEE);tr.append(u*CF[t,j]*(1-FEE)/c-1)
        if t in E:
            o=OKU[t].copy()
            if luck: o&=LKM[int(D[t+1]>=20240101)]
            if big: o&=CAPM[t]>=np.partition(np.nan_to_num(np.where(PREF,0,CAPM[t])),-big)[-big]
            if sub is not None: o&=sub
            v=np.where(o,sc[t] if rnd is None else rnd.random(NK),np.nan);z=np.argsort(-np.nan_to_num(v,nan=-9e9))[:n];pend=[j for j in z if not np.isnan(v[j])]
            if idx and not UP[t]: pend=[]
        if t>=a: eq.append(cash+sum(u*CF[t,j] for j,(u,c) in P.items()))
    return np.array(eq),np.array(tr+[u*CF[b-1,j]/c-1 for j,(u,c) in P.items()]),1
def rl(nm,sc,**k):
    a,b,c=num(rank(sc,**k)),num(rank(sc,t1=20221231,**k)),num(rank(sc,t0=20230102,**k));print(f"{nm:34s} 1년 {a[0]:+6.1f}% 하락 {a[1]:6.1f}% {a[2]:4d}번 이김 {a[3]:3.0f}% | ~22 {b[0]:+6.1f}% {b[1]:6.1f}% | 23~ {c[0]:+6.1f}% {c[1]:6.1f}%",flush=True)
if __name__=='__main__':
    for n,sc in SC.items():
        rl(n+' 10종목',sc);rl('   20종목',sc,n=20);rl('   시총 400위 안 10',sc,big=400);rl('   운 업종 10',sc,luck=True);rl('   운+지수200일선 10',sc,luck=True,idx=True);rl('   지수200일선 10',sc,idx=True)
