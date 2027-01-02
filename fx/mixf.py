import sys;sys.path[:0]=['/tmp/fx','/tmp/mm']
from final import *
import idle as J
d=J.d;v=J.B['o'];T_=.846;etf=(.5*J.ndx+.5*J.gold)*T_;o=order(score(),120);x=run(o,full=True,**A);ea=x['eq'];assert len(ea)==len(d)
ra=np.r_[0,ea[1:]/ea[:-1]-1];r5=np.r_[0,v['TOP5']['eq'][1:]/v['TOP5']['eq'][:-1]-1];te=J.ov(v['TOP5']['eq'],v['TOP5']['cash'],etf);rt=np.r_[0,te[1:]/te[:-1]-1]
mo=d//100;nm=np.r_[True,mo[1:]!=mo[:-1]]
def mix(rs,ws):
    w=np.array(ws,float);h=w.copy();e=[]
    for t in range(len(d)):
        if nm[t] and t: h=h.sum()*w
        h=h*(1+np.array([r[t] for r in rs]));e.append(h.sum())
    return np.array(e)
i=np.searchsorted(d,20230101)
def rep(n,e): x,y=e[:i],e[i:]/e[i];print(n.ljust(28),'%.1f/%.1f'%J.st(e),'| ~22 %.1f/%.1f'%J.st(x),'| 23~ %.1f/%.1f'%J.st(y))
rep('TOP5',np.cumprod(1+r5));rep('TOP5+ETF',te);rep('A',ea)
for w in(.2,.3,.5): rep(f'TOP5+ETF {1-w:.1f} + A {w}',mix([rt,ra],[1-w,w]))
m=lambda r:pd.Series(np.cumprod(1+r)).iloc[::21].pct_change().dropna();print('월 상관',round(np.corrcoef(m(r5),m(ra))[0,1],2))
y=d//10000;print('A 2026 월별',[round(float(ea[mo==q][-1]/ea[mo<q][-1]-1)*100) for q in np.unique(mo[y==2026])]);ks=J.P['^KS11'].reindex(d).ffill().to_numpy();print('코스피 월별',[round(float(ks[mo==q][-1]/ks[mo<q][-1]-1)*100) for q in np.unique(mo[y==2026])])
