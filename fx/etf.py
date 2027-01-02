from lab import *
A_=pd.read_csv('/tmp/fx/as.csv.gz');A_['d']=A_.d.astype(int);qa=A_.pivot_table(index='d',columns='s',values='adj',aggfunc='last');fx=qa['KRW=X'].ffill();fx=fx.where((fx/fx.rolling(5,center=True,min_periods=1).median()-1).abs()<.03).ffill()
ad=sorted(set(qa.index)|set(D));us=pd.DataFrame({'q':qa['QQQ'].ffill()*fx,'g':qa['GLD'].ffill()*fx}).reindex(ad).ffill().shift(1).reindex(D).pct_change().fillna(0)
k=qa[['133690.KS','132030.KS','153130.KS']].reindex(ad).ffill().reindex(D).pct_change();Rq=k['133690.KS'].where(D>20101101,us.q).fillna(0).to_numpy();Rg=k['132030.KS'].where(D>20101101,us.g).fillna(0).to_numpy();Rb=k['153130.KS'].fillna(.03/246).to_numpy()
TAX=.846;ETF=(.5*Rq+.5*Rg)*TAX
def st(e): return (e[-1]**(246/len(e))-1)*100,(e/np.maximum.accumulate(np.maximum(e,1))-1).min()*100
def ov(r,x=None,t0=20060101,fee=.001):
    eq,c=r['eq'],r['cash'];i=np.searchsorted(D,t0);R=(ETF if x is None else x)[i:i+len(eq)];z=np.r_[eq[0]-1,eq[1:]/eq[:-1]-1];f=np.r_[c[0],c[:-1]];return z+f*R-fee*np.abs(np.diff(np.r_[f[0],f]))
ER={'06~11':(20060101,20111231),'12~16':(20120101,20161231),'17~22':(20170101,20221231),'23~26':(20230101,20991231),'전체':(20060101,20991231)}
d6=D[np.searchsorted(D,20060101):]
def eras(z): return ' | '.join(k+' %+.0f/%.0f'%st(np.cumprod(1+z[(d6>=a)&(d6<=b)])) for k,(a,b) in ER.items())
def full(o,**x): return run(o,t0=20060101,full=True,**x)
