import os,sys;sys.path.insert(0,'/tmp/dl');sys.path.insert(0,'/tmp/mm');import idle as J,numpy as np
os.chdir('/tmp/dl');s=open('/tmp/dl/simC.py').read().replace("/tmp/st/js.so","/tmp/mm/jc.so").replace("eq=np.ones(T)","eq=np.ones(2*T)").replace("eq=eq[i:b]","eq=eq[i:b],cash=eq[T+i:T+b]");exec(s)
etf=(.5*J.ndx+.5*J.gold)*.846;cut=np.searchsorted(J.d,20230101);rng=np.random.default_rng(3);H=[rng.random(n)<.5 for _ in range(30)]
def rep(nm,r):
    e=J.ov(r['eq'],r['cash'],etf);x,y=e[:cut],e[cut:]/e[cut];return f"{nm:5s} 주식만 {r['c']:.1f}/{r['m']:.1f} {r['n']}번 이김{r['w']/max(r['n'],1)*100:.0f} 쉼{r['cash'].mean()*100:.0f} | +ETF %.1f/%.1f"%J.st(e)+" | ~22 %.1f/%.1f"%J.st(x)+" | 23~ %.1f/%.1f"%J.st(y)
for SL in(2,3,4,5,6,8):
    JL=ct.CDLL(f'/tmp/mm/j{SL}.so').sim;JL.restype=ct.c_int
    for m,(k,s_) in MD.items():
        a=sig(k);r=run(a,s_);h=[]
        for z in H: q=run([e for e in a if z[e[2]]],s_);e=J.ov(q['eq'],q['cash'],etf);h.append(J.st(e))
        print(SL,'칸',rep(m,r),'| 절반종목 %.1f/%.1f'%tuple(np.median(h,0)),flush=True)
