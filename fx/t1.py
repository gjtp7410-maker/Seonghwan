from lab import *
S={}
S['고점+저변동']=rk('hi750')+1-rk('vol250')
S['고점+저변동+한산']=rk('hi750')+1-rk('vol250')+1-rk('to')
S['ML가격']=np.load('/tmp/fx/pred1.npy')
S['+가치']=S['고점+저변동+한산']+(rk('BP')+rk('SP')+rk('CP'))*.67
S['가치만']=rk('BP')+rk('SP')+rk('CP')+rk('EY')
S['가치+모멘텀']=S['가치만']+2*rk('hi250')
S['성장+고점']=rk('hi250')+rk('dO')+rk('dS')
S['성장+고점+저평가']=rk('hi250')+rk('dO')+rk('EY')+rk('SP')
for n,s in S.items():
    o=order(np.where(U,s,np.nan))
    for kw in(dict(slots=10,hard=.1,trail=.3,arm=.2),dict(slots=10,hard=.2,ns=100),dict(slots=20,hard=.99,ns=60),dict(slots=10,hard=.1,uma=120),dict(slots=10,hard=.1,trail=.3,arm=.2,mk='K200'),dict(slots=5,hard=.1,trail=.3,arm=.2,mk='b60',cut=.25,addw=1)):
        print(f"{n:12s}",str(kw)[5:-1][:58].ljust(58),'06~16 '+f(run(o,t0=20100104 if n=='ML가격' else 20060101,t1=20161231,**kw)) if n in('고점+저변동','고점+저변동+한산','ML가격') else '','| 17~22',f(run(o,t1=20221231,**kw)))
