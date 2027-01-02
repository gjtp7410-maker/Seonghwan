import pandas as pd,numpy as np,pickle
B=pickle.load(open('/tmp/mm/base.pkl','rb'));d=B['d'];A=pd.read_csv('/tmp/fx/as.csv.gz');A['d']=A.d.astype(int);P=A.pivot_table(index='d',columns='s',values='adj',aggfunc='last').reindex(sorted(set(A.d)|set(d))).ffill()
kr=P.loc[d];
def sgn(s,n=200): x=P[s].dropna();return (x>x.rolling(n).mean()).shift(1).reindex(d).ffill().fillna(False).to_numpy().astype(bool)
R=kr.pct_change().fillna(0);cash=R['153130.KS'].to_numpy();ndx=R['133690.KS'].to_numpy();gold=R['132030.KS'].to_numpy();up=sgn('133690.KS');gu=sgn('132030.KS')
AS={'현금':0*cash,'단기채권':cash,'나스닥':ndx,'나스닥(200일선 위만, 아니면 단기채)':np.where(up,ndx,cash),'금':gold,'나스닥·금 반반(추세)':.5*np.where(up,ndx,cash)+.5*np.where(gu,gold,cash),'코스피200':R['069500.KS'].to_numpy()}
def st(e): return (e[-1]**(246/len(e))-1)*100,(e/np.maximum.accumulate(e)-1).min()*100
def ov(eq,c,r,fee=.001):
    x=np.r_[0,eq[1:]/eq[:-1]-1];f=np.r_[c[0],c[:-1]];t=x+f*r-fee*np.abs(np.diff(np.r_[f[0],f]));return np.cumprod(1+t)
if __name__=='__main__':
    i=np.searchsorted(d,20230101)
    for nm,v in B['o'].items():
        for a,r in AS.items(): e=ov(v['eq'],v['cash'],r);x,y=e[:i],e[i:]/e[i];print(nm,a.ljust(22),'전체 %.1f/%.1f'%st(e),'| ~22 %.1f/%.1f'%st(x),'| 23~ %.1f/%.1f'%st(y))
