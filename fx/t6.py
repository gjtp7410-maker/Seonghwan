import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from t4 import *
import sys,pickle;sys.path.insert(0,'/tmp/mm')
o=order(sc(2,'hi250',1),120);X=dict(slots=10,hard=.2,ns=60,mk='K200+폭',mexit='K200',volw=1);rM=full(o,**X);zM=ov(rM)
B=pickle.load(open('/tmp/mm/base.pkl','rb'));d5=B['d'];i5=np.searchsorted(d6,d5[0]);assert (d6[i5:]==d5).all();ze=ETF[np.searchsorted(D,20060101):]
def lay(v,x,fee=.002):  # TOP5 먼저, 쉬는 돈은 x로
    eq,c=v['eq'],v['cash'];z=np.r_[eq[0]-1,eq[1:]/eq[:-1]-1];f=np.r_[c[0],c[:-1]];return z+f*x-fee*np.abs(np.diff(np.r_[f[0],f]))
s=lambda z:'%.1f/%.1f'%st(np.cumprod(1+z));dd=d5
def rep(n,z): y=dd//10000;print(n.ljust(24),s(z),'| ~22',s(z[dd<20230101]),'| 23~',s(z[dd>=20230101]),{int(q)%100:round(float(np.prod(1+z[y==q])-1)*100) for q in np.unique(y)})
if __name__=='__main__':
    T5=B['o']['TOP5'];r5=np.r_[T5['eq'][0]-1,T5['eq'][1:]/T5['eq'][:-1]-1];m=zM[i5:];e=ze[i5:]
    rep('TOP5',r5);rep('TOP5+ETF',lay(T5,e));rep('M(+ETF)',m);rep('TOP5→M→ETF',lay(T5,m))
    for w in(.3,.5,.7): rep(f'쉬는 돈 M{w}:ETF{1-w:.1f}',lay(T5,w*m+(1-w)*e))
    for a in('보조1','보조2'): v=B['o'][a];rep(a+'→M→ETF',lay(v,m))
    q=lambda r:pd.Series(np.cumprod(1+r)).iloc[::21].pct_change().dropna();print('월 상관 TOP5·M',round(np.corrcoef(q(r5),q(m))[0,1],2),'TOP5·ETF',round(np.corrcoef(q(r5),q(e))[0,1],2))
