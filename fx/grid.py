"""고른 재료만으로 촘촘히: 2017~2022만. 이웃까지 좋은 자리를 고름"""
import sys
sys.argv=['x','1','0'];src=open('srch.py').read().split("out=[];t0=time.time()")[0];exec(src)
import itertools,time
S1=[]
for d1,(h,hw),mw,lw in itertools.product((1,2),(('hi250',1),('hi250',2),('hi60',1),('hi750',1)),(0,.5,1),(0,.5)):
    S1.append((f"매출{d1} {h}*{hw} 모멘텀{mw} 소형{lw}",d1*R[('+','dS')]+hw*R[('+',h)]+mw*R[('+','r250_20')]+lw*R[('-','lm')]))
GT={'고점15%+흑자+증가':GATE['고점15%+흑자+증가'],'고점15%':GATE['고점15%'],'고점25%+증가':GATE['고점25%+증가'],'1년+':GATE['1년+'],'흑자':GATE['흑자']}
EX=[dict(slots=s,hard=h,ns=ns,uma=u,trail=t,mk=m,mexit=me) for s in(5,8,10) for h in(.1,.15,.2) for ns in(30,60,100) for u in(0,60) for t in(0,.2) for m in('K200','K120') for me in(None,'K200')]
print(len(S1)*len(GT)*len(EX));part=int(__import__('os').environ['PART']);out=[];t0=time.time()
for a,((n,s),(g,G_)) in enumerate(itertools.product(S1,GT.items())):
    if a%2!=part: continue
    o=ordS(np.where(U0&G_,s,-np.inf).astype(np.float32))
    for e,x in enumerate(EX):
        if (e+a//2)%3: continue
        h=[run(o,t1=20221231,skip=z,**x) for z in half];q=run(o,t1=20221231,**x);out.append(dict(s=n,g=g,e=e,c=q['c'],m=q['m'],w=q['w'],n=q['n'],hc=np.mean([z['c'] for z in h]),hm=np.mean([z['m'] for z in h]),hw=np.mean([z['w'] for z in h]),**{k:x[k] for k in x}))
pd.DataFrame(out).to_pickle(f'G{part}.pkl');print(len(out),time.time()-t0)
