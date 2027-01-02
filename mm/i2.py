from idle import *
v=B['o']['TOP5'];i=np.searchsorted(d,20230101)
def rep(n,r): e=ov(v['eq'],v['cash'],r);x,y=e[:i],e[i:]/e[i];yr=[round(float(e[np.searchsorted(d,(q+1)*10000)-1]/(e[np.searchsorted(d,q*10000)-1] if np.searchsorted(d,q*10000) else 1)-1)*100) for q in range(2017,2027)];print(n.ljust(26),'%.1f/%.1f'%st(e),'| ~22 %.1f/%.1f'%st(x),'| 23~ %.1f/%.1f'%st(y),'|',yr)
T_=.846
rep('현금',0*cash);rep('단기채 세후',cash*T_)
for w in(.3,.5,.7): rep(f'나{w} 금{1-w:.1f} 추세 세후',(w*np.where(up,ndx,cash)+(1-w)*np.where(gu,gold,cash))*T_);rep(f'나{w} 금{1-w:.1f} 그냥 보유 세후',(w*ndx+(1-w)*gold)*T_)
for n in(100,150,200,250):
    a,b=sgn('133690.KS',n),sgn('132030.KS',n);rep(f'{n}일선 반반 세후',(.5*np.where(a,ndx,cash)+.5*np.where(b,gold,cash))*T_)
# 2006~2016 ETF 부분만(원화, 미국 ETF로)
Q=P[['QQQ','GLD','KRW=X','SHY']].ffill();k=Q['KRW=X'];S=pd.DataFrame({'q':Q.QQQ*k,'g':Q.GLD*k}).dropna();s=S.loc[20050103:20161231];
r=s.pct_change().fillna(0);m=(s>s.rolling(200).mean()).shift(1).fillna(False);z=r.where(m,0);e=(1+.5*z.q+.5*z.g).cumprod().loc[20060101:];h=(1+.5*r.q+.5*r.g).cumprod().loc[20060101:]
for n,x in(('추세 반반',e),('그냥 반반',h)): x=x/x.iloc[0];print('2006~2016 원화',n,'%.1f/%.1f'%((x.iloc[-1]**(1/11)-1)*100,(x/x.cummax()-1).min()*100))
