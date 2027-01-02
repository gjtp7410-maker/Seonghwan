from eng import *
S={};M25=roll(C,25,'mean');DV=C/M25-1;pos=(C-L)/np.where(H>L,H-L,np.nan);VOL=roll(np.abs(CH),60,'mean',40)
med=np.nanmedian(np.where(OKU,VOL,np.nan),1)[:,None];TH=np.where(VOL<=med,-.20,-.30)
Lm=roll(L,5,'min');tgt_line=M25
def bnf(th,p=.5,stop=True,mk=None,cap=None):
    was=lag(DV)<=th  # 어제 기준을 넘김
    s=OKU&was&(DV<0)&(pos>=p)&(C>=lag(C))
    if cap is not None: s&=cap
    return s
def go(s,stop=True,maxd=None):
    out=[]
    for j in np.flatnonzero(s.any(0)):
        free=0
        for t in np.flatnonzero(s[:,j]):
            if t<free: continue
            p=C[t,j];st=min(L[t,j],L[t-1,j] if not np.isnan(L[t-1,j]) else L[t,j])*.998 if stop else 0;pa=[1.];cl=False;r=None
            for g in range(t+1,T):
                c,o=C[g,j],O[g,j]
                if np.isnan(c):
                    pa.append(CF[g,j]/p)
                    if g>LAST[j]: cl=True;break
                    continue
                lock=DNLOCK[g,j] or np.isnan(o)
                if L[g,j]<=st and not lock: pa.append(min(o,st)/p);cl=True;break
                m=M25[g-1,j]
                if H[g,j]>=m and not lock: pa.append(max(o,m)/p);cl=True;break
                pa.append(c/p)
                if g>=LAST[j] and LAST[j]<T-1: cl=True;break
                if maxd and g-t>=maxd: cl=True;break
            pa=np.array(pa);free=t+len(pa);out.append(dict(k=K[j],j=j,g0=t,d=int(D[t]),pa=pa,cl=cl,r=pa[-1]*(1-FEE)/(1+FEE)-1,rk1=max((p-st)/p,.02) if stop else .1,tv=AM[t,j],o=DV[t,j]))
    return out
rk=(-np.where(OKU,AM,0)).argsort(1).argsort(1)
S['BNF 이격 업종별']=go(bnf(TH));S['BNF 이격 −20 모두']=go(bnf(-.2));S['BNF 이격 −30 모두']=go(bnf(-.3));S['BNF 마감 위 30%']=go(bnf(TH,.7));S['BNF 손절 없이']=go(bnf(TH),False);S['BNF 거래대금 300위']=go(bnf(TH,cap=rk<300));S['BNF 일주일 안']=go(bnf(TH),maxd=5)
pickle.dump(S,open('m7.pkl','wb'))
if __name__=='__main__':
    for n,X in S.items(): line(n,X,risk=.01,cap=.2,slots=10)
