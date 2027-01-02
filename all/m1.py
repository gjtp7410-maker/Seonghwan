from eng import *
S={}
def ma(n): return roll(C,n,'mean')
hi=lambda n:lag(roll(H,n,'max'));lo=lambda n:lag(roll(L,n,'min'))
V50=lag(roll(V,50,'mean'));OK1=lag(OKU.astype(float))>0
# 터틀
h20,l10,h55,l20=hi(20),lo(10),hi(55),lo(20);N1=lag(ATR)
brk=lambda h:(H>=h)&OK1
def turtle(h,l,skip):
    out=[];B=brk(h);P=np.maximum(O,h)
    for j in np.flatnonzero(B.any(0)):
        free=0;win=False
        for t in np.flatnonzero(B[:,j]):
            if t<free: continue
            p=P[t,j];n=N1[t,j]
            if np.isnan(p) or np.isnan(n) or UPLOCK[t,j] or n<=0: continue
            s0=p-2*n
            if s0<=0: continue
            pa,cl=run(j,t,p,s0,None,None,np.maximum(lo_next[l][:,j],0),None,None,False)
            free=t+len(pa);r=pa[-1]*(1-FEE)/(1+FEE)-1;w0=win;win=r>0
            if skip and w0: continue
            out.append(dict(k=K[j],j=j,g0=t,d=int(D[t]),pa=pa,cl=cl,r=r,rk1=(p-s0)/p,tv=AM[t,j],o=-np.nan_to_num(AM[t-1,j])))
    return out
lo_next={10:roll(L,10,'min'),20:roll(L,20,'min')}
S['터틀 20일(직전 이익이면 쉼)']=turtle(h20,10,True);S['터틀 20일 전부']=turtle(h20,10,False);S['터틀 55일']=turtle(h55,20,False)
# 래리 윌리엄스: 전날 거래대금 상위 30종목
RK=(-np.where(OK1,lag(A),0)).argsort(1).argsort(1);TOP=(RK<30)&OK1;rg=lag(H-L)
for k in(.5,.7,1.):
    tr=O+k*rg;sig=TOP&(H>=tr)&(rg>0)
    def lw(opt):
        out=[]
        for t,j in zip(*np.nonzero(sig)):
            p=tr[t,j];s=p-.5*rg[t,j]
            if UPLOCK[t,j] or p>PC[t,j]*1.295 or t+1>=T: continue
            pa=[];cl=False
            if (C[t,j]<=s) or (not opt and L[t,j]<=s): pa=[s/p];cl=True
            else:
                pa=[C[t,j]/p]
                for g in range(t+1,min(t+60,T)):
                    if np.isnan(O[g,j]): pa.append(CF[g,j]/p);continue
                    if O[g,j]>p or O[g,j]<=s: pa.append(O[g,j]/p);cl=True;break
                    if L[g,j]<=s: pa.append(s/p);cl=True;break
                    pa.append(C[g,j]/p)
            pa=np.array(pa);out.append(dict(k=K[j],j=j,g0=t,d=int(D[t]),pa=pa,cl=cl,r=pa[-1]*(1-FEE)/(1+FEE)-1,rk1=(p-s)/p,tv=AM[t,j],o=-lag(A)[t,j] if False else RK[t,j]))
        return out
    S[f'윌리엄스 {k} (나쁘게 가정)']=lw(False);S[f'윌리엄스 {k} (좋게 가정)']=lw(True)
pickle.dump(S,open('m1.pkl','wb'))
for n,X in S.items(): line(n,X,risk=.01 if '터틀' in n else 9,cap=.1,slots=10)
