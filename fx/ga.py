import pandas as pd
d=pd.concat([pd.read_pickle('G0.pkl'),pd.read_pickle('G1.pkl')]);d['sc']=d.hc/(-d.hm)**.5
d[['a','h','mo','lo']]=d.s.str.split(' ',expand=True);d['mexit']=d.mexit.fillna('없음')
print('전체 평균',d[['c','m','hc','hm','w','sc']].mean().round(1).to_dict())
for c in('a','h','mo','lo','g','slots','hard','ns','uma','trail','mk','mexit'): print(c,d.groupby(c)[['hc','hm','hw','sc']].mean().round(2).to_dict('index'))
