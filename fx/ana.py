import pickle,sys,pandas as pd,numpy as np
R=[];k=0
for f in sys.argv[1:]: a,b=pickle.load(open(f,'rb'));k+=a;R+=b
d=pd.DataFrame(R);d['sc']=d.hc/(-d.hm)**.5;d['sf']=d.c/(-d.m)**.5;print('시험',k,'남음',len(d));tot=len(d)
d['z']=d.hc.rank(pct=True)*.5+(-(-d.hm)).rank(pct=True)*.5
def show(x):
    for _,r in x.iterrows(): X=r.x;print(f"{r.c:5.1f}/{r.m:5.1f} {r.n}번 {r.w:.0f}% 절반 {r.hc:.1f}/{r.hm:.1f} 최저 {r.hmin:.1f} 이김 {r.hw:.0f} |",' '.join(f'{a}*{b:g}' for a,b in r.f),'|',r.g,r.am,'|',' '.join(f'{a}={b}' for a,b in X.items() if b))
show(d.sort_values('sc',ascending=False).head(14));print('-- 이기는 비율 37%↑');show(d[d.hw>=40].sort_values('sc',ascending=False).head(8))
t=d.sort_values('sc',ascending=False).head(max(100,len(d)//20));from collections import Counter
c1=Counter(a for f in t.f for a,_ in f);c0=Counter(a for f in d.f for a,_ in f);print('많이 나온 재료',sorted([(a,round(c1[a]/len(t)/(c0[a]/tot),2),c1[a]) for a in c0 if c1[a]>5],key=lambda z:-z[1])[:16])
for c in('g',): print(Counter(t[c]).most_common(6))
for c in('slots','hard','trail','uma','mx','ns','addw','cut','volw','mk','mexit'): print(c,[(a,round(n/len(t)/((d.x.map(lambda z:z[c])==a).mean() if a is not None else 1),2)) for a,n in Counter(t.x.map(lambda z:z[c])).most_common(6)])
