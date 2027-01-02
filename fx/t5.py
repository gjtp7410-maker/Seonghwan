from t4 import *
import io,contextlib,itertools
o=order(sc(2,'hi250',1),120);X=dict(slots=10,hard=.2,ns=60,mk='K200+폭',mexit='K200',volw=1)
print('\n== 튼튼한가');r=full(o,**X);print('기준',eras(ov(r)),f"{r['n']}번 이김 {r['w']:.0f}% 쉼 {r['cash'].mean()*100:.0f}%",yrs(ov(r)))
for f_ in(.0025,.004): print('비용 편도',f_,eras(ov(full(o,fee=f_,**X))))
h=[]
for i in range(20): h.append([v for (a,b) in ER.values() for v in st(np.cumprod(1+(lambda z:z[(d6>=a)&(d6<=b)])(ov(full(o,skip=(np.random.default_rng(i).random(N)<.5).astype(np.uint8),**X)))))])
print('절반 종목 가운데값',np.median(h,0).round(0),'최저',np.min(h,0).round(0)[::2])
g=[]
for a,(hh,hw),mo,s,ns,hd in itertools.product((0,1,2,3),(('hi250',1),('hi60',1)),(.5,1,2),(8,10,15),(40,60,100),(.15,.2,.3)):
    if (hash((a,mo,s))+ns)%2: continue
    z=ov(full(order(sc(a,hh,mo),120),**dict(X,slots=s,ns=ns,hard=hd)));g.append([a,mo,s,ns,hd]+[v for q in ER.values() for v in st(np.cumprod(1+z[(d6>=q[0])&(d6<=q[1])]))])
g=np.array(g);print('이웃',len(g),'평균',g[:,5:].mean(0).round(0),'하위10%',np.percentile(g[:,5:],10,0).round(0)[::2])
for c,n in enumerate(('매출','모멘텀','칸','밖','손절')): print(n,{float(v):g[g[:,c]==v][:,5:].mean(0).round(0).tolist() for v in np.unique(g[:,c])})
e1=E.copy()
