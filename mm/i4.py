from idle import *
v=B['o']['TOP5'];i=np.searchsorted(d,20230101);T_=.846;g=lambda s:R[s].to_numpy()
sp=P['^GSPC'].reindex(d).ffill();fx=P['KRW=X'].reindex(d).ffill();tl=(P['IEF']*P['KRW=X']).reindex(d).ffill().pct_change().fillna(0).to_numpy();spy=(P['SPY']*P['KRW=X']).reindex(d).ffill().pct_change().fillna(0).to_numpy()
C={'나스닥50 금50':.5*ndx+.5*gold,'S&P50 금50':.5*spy+.5*gold,'나스닥40 금30 미국채30':.4*ndx+.3*gold+.3*tl,'1/3씩 나·금·국고10':(ndx+gold+g('148070.KS'))/3,'나스닥25 금25 단기채50':.25*ndx+.25*gold+.5*cash,'나스닥100':ndx,'미국채10':tl,'국고10':g('148070.KS'),'코스피200 50 금50':.5*g('069500.KS')+.5*gold}
for n,r in C.items():
    r=r*T_;e=ov(v['eq'],v['cash'],r);x,y=e[:i],e[i:]/e[i];a=np.cumprod(1+r);print(n.ljust(20),'TOP5+ %.1f/%.1f'%st(e),'| ~22 %.1f/%.1f'%st(x),'| 23~ %.1f/%.1f'%st(y),'| ETF만 %.1f/%.1f'%st(a),'| 상관',round(float(np.corrcoef(pd.Series(a).iloc[::21].pct_change().dropna(),pd.Series(v['eq']).iloc[::21].pct_change().dropna())[0,1]),2))
