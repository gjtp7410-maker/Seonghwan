from eng import *;from luckset import SETS
S=pickle.load(open('m1.pkl','rb'));S.update(pickle.load(open('m2.pkl','rb')))
# 1) 틀이 공정한지: 아무 날 아무 종목을 사서 20일 들고 있기
rng=np.random.default_rng(1);s=OKU&(rng.random(OKU.shape)<.004);line('아무거나 20일 보유',make(s,maxd=20,key=rng.random(OKU.shape)),risk=9,cap=.1)
d0=np.searchsorted(D,20170417);print('코스피',round((KC[-1]/KC[d0])**(246/(T-d0))*100-100,1),'%/년 하락',round((KC[d0:]/np.maximum.accumulate(KC[d0:])-1).min()*100,1))
# 2) 매매 3건을 실제 값으로 다시 계산
for n in('오닐','잰저','볼린저 W바닥'):
    for x in [z for z in S[n] if z['cl'] and z['d']>20240101][5:7]:
        j,g=x['j'],x['g0'];e=g+len(x['pa'])-1;f=RAW[g,j]/C[g,j];fe=RAW[e,j]/C[e,j];print(n,N[j],int(D[g]),'시가',round(O[g,j]*f),'→',int(D[e]),'시',round(O[e,j]*fe),'저',round(L[e,j]*fe),'종',round(RAW[e,j]),'배수',round(x['pa'][-1],3),'보유',len(x['pa']))
# 3) 운 업종만
ok=lambda S_,x:x['k'] in S_[0 if x['d']<20240101 else 1]
W=SETS['흥+흉 다']
for n,X in S.items():
    if '윌리엄스' in n and ('나쁘게' in n or '0.7' in n): continue
    eq=('윌리엄스' in n or '15·150' in n);line('운 '+n,[x for x in X if ok(W,x)],risk=9 if eq else .01,cap=.1 if '윌리엄스' in n or '터틀' in n else .2)
