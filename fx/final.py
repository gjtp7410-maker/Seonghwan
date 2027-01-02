import sys;sys.path[:0]=['/tmp/fx','/tmp/mm']
from lab import *
import itertools,pickle
ok=lambda n:np.where(np.isfinite(rk(n)),rk(n),.4)
def score(a=2,h='hi60',mo=.5): return np.where(U&(feat('hi250')>=-.15),a*ok('dS')+ok(h)+mo*ok('r250_20'),np.nan)
A=dict(slots=8,hard=.1,ns=30,uma=60,trail=.2,mk='K200')
if __name__=='__main__':
    o=order(score(),120)
    for n,(a,b) in {'17~22':(20170417,20221231),'23~26 (숨김)':(20230102,99999999),'전체':(20170417,99999999)}.items(): print('A',n,f(run(o,t0=a,t1=b,**A)))
    print('이웃 (찾은 기간 | 숨긴 기간)');r=[]
    for a,h,mo in itertools.product((1,2),('hi60','hi250'),(0,.5,1)):
        o=order(score(a,h,mo),120)
        for s,ns,u,t in itertools.product((5,8,10),(30,60),(0,60),(0,.2)):
            x=dict(A,slots=s,ns=ns,uma=u,trail=t);r.append([run(o,t1=20221231,**x)[k] for k in 'cmw']+[run(o,t0=20230102,**x)[k] for k in 'cmw'])
    r=np.array(r);print(len(r),'평균',r.mean(0).round(1),'하위10%',np.percentile(r,10,0).round(1),'숨긴 기간 +비율',(r[:,3]>0).mean(),'상관',np.corrcoef(r[:,0],r[:,3])[0,1].round(2))
    o=order(score(),120);x=run(o,full=True,**A);e=x['eq'];dd=x['d']//10000;print('해마다',{int(y):round(float(e[dd==y][-1]/(e[dd<y][-1] if (dd<y).any() else 1)-1)*100) for y in np.unique(dd)})
    t=x['tr'];t=t[np.argsort(-t[:,3])];print('큰 매매',[(N_[int(q[0])],int(D[int(q[1])]),round(q[3]*100)) for q in t[:8]])
