import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/tmp/fx/t8.py').read())
o=order(np.where(W,S,np.nan),120);r=full(o,**X);z=ov(r)
print('M운',f"{r['n']}번 이김 {r['w']:.0f}% 쉼 {r['cash'].mean()*100:.0f}%");tr=r['tr'];g=D[tr[:,1].astype(int)];q=tr[g>=20170417];print('2017~',len(q),'이김',round((q[:,3]>0).mean()*100),'평균',round(q[:,3].mean()*100,1),'이길때',round(q[q[:,3]>0,3].mean()*100),'질때',round(q[q[:,3]<=0,3].mean()*100));t=q[np.argsort(-q[:,3])][:6];print([(N_[int(a[0])],int(D[int(a[1])]),round(a[3]*100)) for a in t])
# 따로 짠 파이썬 모의계좌
import lab;LOW=lab.L;H=lab.H;wk={int(e):i for i,e in enumerate(E)};a=np.searchsorted(D,20060101);cash=1.;H_={};pend=set();buys=[];eq=[];val=1.;mk=MKT['K200+폭'];k2=MKT['K200'];V=X_=feat('vol60')
for t in range(a,len(D)):
    for j in list(H_):
        p=H_[j];op,cl=O[t,j],C[t,j];y=CF[t-1,j];dead=t>last[j]
        out=None
        if dead: out=CF[t,j]
        else:
            lock=(not(op>0)) or (cl/y-1<=-.285 and H[t,j]==LOW[t,j])
            if j in pend and not lock: out=op
            elif np.isfinite(cl) and not lock and op<=p[1]*.8: out=op
        if out is not None: cash+=p[0]*out*.9985;del H_[j];pend.discard(j)
    for j,w in buys:
        if len(H_)>=10: break
        if not(O[t,j]>0) or O[t,j]/CF[t-1,j]-1>=.285 or j in H_: continue
        m=min(val/10*w,cash)
        if m<val/10*.3: break
        H_[j]=(m/(O[t,j]*1.0015),O[t,j]);cash-=m
    buys=[]
    for j in list(H_):
        p=H_[j];lo=LOW[t,j]
        if not np.isfinite(C[t,j]) or not(O[t,j]>0): continue
        if lo<=p[1]*.8:
            if C[t,j]/CF[t-1,j]-1<=-.285 and H[t,j]==lo: pend.add(j);continue
            cash+=p[0]*min(O[t,j],p[1]*.8)*.9985;del H_[j];pend.discard(j)
    val=cash+sum(p[0]*CF[t,j] for j,p in H_.items());i=wk.get(t)
    for j in H_:
        if np.isfinite(C[t,j]) and (not k2[t] or (i is not None and o[1][i,j]>=60)): pend.add(j)
    if i is not None and mk[t]: buys=[(int(j),float(np.clip(.025/V[i,j],.4,1.5))) for j in o[0][i] if j>=0 and j not in H_]
    eq.append(val)
eq=np.array(eq);print('C',round(r['eq'][-1],3),'파이썬',round(eq[-1],3),'가장 크게 다른 날',np.abs(eq/r['eq']-1).max().round(4))
