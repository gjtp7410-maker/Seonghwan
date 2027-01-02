from etf import *;from final import ok
def sc(a,h,mo,gate=-.15): return np.where(U&(feat('hi250')>=gate),a*ok('dS')+ok(h)+mo*ok('r250_20'),np.nan)
print('ETF만',eras(ETF[np.searchsorted(D,20060101):]))
for n,s in {'모멘텀+고점':sc(0,'hi250',1),'매출+모멘텀+고점':sc(2,'hi60',.5),'매출+모멘텀1+고점250':sc(2,'hi250',1),'매출1+모멘텀1':sc(1,'hi250',1)}.items():
    o=order(s,120)
    for xn,x in {'20칸':dict(slots=20,hard=.2,ns=60,mk='K200',mexit='K200'),'10칸':dict(slots=10,hard=.2,ns=60,mk='K200',mexit='K200'),'10칸 추적20':dict(slots=10,hard=.15,ns=60,trail=.2,uma=60,mk='K200',mexit='K200')}.items():
        r=full(o,**x);z=np.r_[r['eq'][0]-1,r['eq'][1:]/r['eq'][:-1]-1];print(n,xn,'주식만',eras(z),f"{r['n']}번 {r['w']:.0f}%");print(' '*10,'+ETF  ',eras(ov(r)))
