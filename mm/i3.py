from idle import *
Q=P[['QQQ','GLD','KRW=X','^KS11']].loc[20050103:20161231].ffill();k=Q['KRW=X'];j=k.pct_change();print('환율 튐',j[abs(j)>.03].round(3).to_dict());k2=k.rolling(5,center=True,min_periods=1).median();k=k.where(abs(k/k2-1)<.03,k2)
S=pd.DataFrame({'q':Q.QQQ*k,'g':Q.GLD*k}).dropna();r=S.pct_change().fillna(0)
for n in(100,200):
    m=(S>S.rolling(n).mean()).shift(1,fill_value=False).astype(float);z=r*m
    for nm,x in(('추세 반반',.5*z.q+.5*z.g),('추세 나스닥',z.q),('추세 금',z.g),('보유 반반',.5*r.q+.5*r.g),('보유 나스닥',r.q),('보유 금',r.g)):
        e=(1+x).cumprod().loc[20060101:];e=e/e.iloc[0];print(n,nm,'%.1f/%.1f'%((e.iloc[-1]**(1/11)-1)*100,(e/e.cummax()-1).min()*100),{y:round(float(e.loc[:y*10000+1231].iloc[-1]/e.loc[:y*10000].iloc[-1]-1)*100) if y>2006 else 0 for y in range(2007,2017)})
