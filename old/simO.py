import sys,os,pickle,json,warnings;warnings.filterwarnings('ignore');sys.path[:0]=['/tmp/old','/home/claude/seonghwan','/tmp/un','/tmp/mm','/tmp/all']
import numpy as np,pandas as pd,ctypes as ct
s=open('/tmp/dl/simC.py').read();s=s.replace('import sigB\nfrom sigB import load','from sigO import load').replace("/tmp/dl/RC.pkl","/tmp/old/RO.pkl").replace("/tmp/dl/matC.pkl","/tmp/old/matO.pkl").replace("/tmp/st/js.so","/tmp/mm/jc.so").replace("eq=np.ones(T)","eq=np.ones(2*T)").replace("eq=eq[i:b]","eq=eq[i:b],cash=eq[T+i:T+b],d=D[i:b]")
g=np.load('/tmp/old/g_old.npz');PP=np.load('/tmp/fx/P.npz');To=len(g['d']);ll=np.minimum(PP['last'],To-1)
Zo=dict(D=g['d'],K=PP['K'],N=PP['N'],last=ll);s=s.replace("Z=np.load('/tmp/cl/m.npz')","Z=Zo")
exec(s);known=set(RW['티커'])
A_=pd.read_csv('/tmp/fx/as.csv.gz');A_['d']=A_.d.astype(int);q=A_.pivot_table(index='d',columns='s',values='close',aggfunc='last');qa=A_.pivot_table(index='d',columns='s',values='adj',aggfunc='last');fx=q['KRW=X'].ffill();fx=fx.where((fx/fx.rolling(5,center=True,min_periods=1).median()-1).abs()<.03).ffill()
et=pd.DataFrame({'q':qa['QQQ'].ffill()*fx,'g':qa['GLD'].ffill()*fx}).reindex(sorted(set(q.index)|set(D))).ffill().shift(1).reindex(D).pct_change().fillna(0);etf=(.5*et.q+.5*et.g).to_numpy()*.846
def st(e): return (e[-1]**(246/len(e))-1)*100,(e/np.maximum.accumulate(np.maximum(e,1))-1).min()*100
def ov(eq,c,r,fee=.001): x=np.r_[0,eq[1:]/eq[:-1]-1];f=np.r_[c[0],c[:-1]];return np.cumprod(1+x+f*r-fee*np.abs(np.diff(np.r_[f[0],f])))
L8=lambda c:('9:' in L.get(c,'') or c in G8)
U_={'운 안 봄':lambda c,d:True,'운 맞음(모르는 회사 뺌)':lambda c,d:c in known and L8(c),'운 맞음(모르는 회사 넣음)':lambda c,d:(c not in known) or L8(c)}
if __name__=='__main__':
    ks=q['^KS11'].reindex(D).ffill()
    for a0,a1 in((20080101,20161231),(20080101,20111231),(20120101,20161231)):
        i,b=np.searchsorted(D,a0),np.searchsorted(D,a1,side='right');k=(ks.iloc[i:b]/ks.iloc[i]).to_numpy();print('==',a0//10000,'~',a1//10000,'코스피 %.1f/%.1f'%st(k),'ETF 반반 %.1f/%.1f'%st(np.cumprod(1+etf[i:b])))
        for u,fn in U_.items():
            for m,(k_,s_) in MD.items():
                r=run(sig(k_,use=fn),s_,t0=a0,t1=a1);print(u.ljust(18),m,f"{r['c']:+.1f}/{r['m']:.1f} {r['n']}번 이김 {r['w']/max(r['n'],1)*100:.0f}% 쉼 {r['cash'].mean()*100:.0f}% | +ETF",'%.1f/%.1f'%st(ov(r['eq'],r['cash'],etf[i:b])))
