from final import *
def sc(a,h,mo,gate=-.15): return np.where(U&(feat('hi250')>=gate),a*ok('dS')+ok(h)+mo*ok('r250_20'),np.nan)
PS={'06~11':(20060101,20111231),'12~16':(20120101,20161231),'17~22':(20170417,20221231),'23~26':(20230102,99999999)}
def row(n,o,x): print(n.ljust(44),' | '.join(k+' %+.0f/%.0f'%(r['c'],r['m']) for k,(a,b) in PS.items() for r in [run(o,t0=a,t1=b,**x)]),flush=True)
for n,s in {'고점60 가까움':sc(0,'hi60',0),'고점+모멘텀':sc(0,'hi60',.5),'고점+모멘텀1':sc(0,'hi250',1),'고점+저변동':np.where(U&(feat('hi250')>=-.15),ok('hi60')+1-ok('vol60'),np.nan),'고점+저변동+모멘텀':np.where(U&(feat('hi250')>=-.15),ok('hi60')+1-ok('vol250')+ok('r250_20'),np.nan),'+매출':sc(2,'hi60',.5)}.items():
    o=order(s,120)
    for xn,x in {'A규칙':A,'A 10칸 시장이탈매도':dict(A,slots=10,mexit='K200'),'느슨 20칸':dict(slots=20,hard=.2,ns=60,mk='K200',mexit='K200'),'추적30':dict(slots=10,hard=.15,trail=.3,mk='K200')}.items(): row(n+' '+xn,o,x)
