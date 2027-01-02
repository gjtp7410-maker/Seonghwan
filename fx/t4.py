from etf import *;from final import ok
def sc(a,h,mo,gate=-.15): return np.where(U&(feat('hi250')>=gate),a*ok('dS')+ok(h)+mo*ok('r250_20'),np.nan)
o=order(sc(2,'hi250',1),120);yy=d6//10000
def yrs(z): return {int(y)%100:round(float(np.prod(1+z[yy==y])-1)*100) for y in np.unique(yy)}
M={'10칸':dict(slots=10,hard=.2,ns=60,mk='K200',mexit='K200'),'20칸':dict(slots=20,hard=.2,ns=60,mk='K200',mexit='K200')}
for n,x in M.items(): z=ov(full(o,**x));print(n,eras(z),yrs(z))
# 시장 문 바꿔 보기
a=MKT['K200'];b=MKT['Q200'];MKT['둘다200']=a&b;MKT['K200+폭']=a&MKT['b60'];MKT['K120']=MKT['K120']
for g in('K200','둘다200','K200+폭','K120'):
    for v in(0,1): z=ov(full(o,slots=10,hard=.2,ns=60,mk=g,mexit='K200',volw=v));print(g,'변동성맞춤' if v else '',eras(z))
