exec(open('/tmp/dl/simA.py').read())
def sg(m,th,from_=0,keep=None):
    a=[]
    for c in CS:
        y={P_[q[0]]:q[1] for q in R[c] if q[m] and q[1]>=th and lucky(c,q[0]) and q[0]>=from_}
        a+=[(t,-rs,IX[c]) for t,rs in y.items() if t-1 not in y]
    a.sort();return a
rng=np.random.default_rng(3);H=[rng.random(n)<.5 for _ in range(40)]
for nm,(m,s) in MD.items():
    for th in(80,81,82,83,84,85,86,88,90,92):
        a=sg(m,th);r=run(a,s);x,y=run(a,s,t1=20221231),run(a,s,t0=20230102);h=np.array([[(u:=run([e for e in a if z[e[2]]],s))['c'],u['m']] for z in H]);w=r['tr'][:,3];w2=np.sort(w)[:-1] if len(w) else w
        print(f"{nm} RS{th}: 연 {r['c']:+5.1f} 하락 {r['m']:6.1f} {r['n']:3d}번 {r['w']/max(r['n'],1)*100:.0f}% | ~22 {x['c']:+.1f}/{x['m']:.0f} 23~ {y['c']:+.1f}/{y['m']:.0f} | 절반 {np.median(h,0).round(1)}",flush=True)
a=sg(2,80);r=run(a,MD['TOP5'][1]);print('18년부터',{k:round(float(v),1) for k,v in run(a,MD['TOP5'][1],t0=20180101).items() if k in('c','m','n','w')})
for x in sorted(r['tr'],key=lambda x:x[1]): print(N_.get(CS[int(x[0])]),D[int(x[1])],D[int(min(x[2],T-1))],round(float(x[3])*100,1),end=' / ')
