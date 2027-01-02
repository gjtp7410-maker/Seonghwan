import numpy as np,pandas as pd
P=np.load('P.npz');D,K,N,Q,last=(P[x] for x in('D','K','N','Q','last'));F=np.load('F.npz');E,U=F['ends'],F['U'];T=len(D);ix={k:i for i,k in enumerate(K)}
f=pd.read_csv('fin2.csv.gz',dtype={'k':str,'rcept_no':str,'reprt_code':str},low_memory=False)
for c in('thstrm_amount','frmtrm_amount','thstrm_add_amount','frmtrm_q_amount','frmtrm_add_amount'): f[c]=pd.to_numeric(f[c],errors='coerce')
f['q']=f.reprt_code.map({'11013':1,'11012':2,'11014':3,'11011':4});f['y']=f.bsns_year.astype(int);f['rd']=pd.to_numeric(f.rcept_no.str[:8],errors='coerce')
f=f.sort_values('rcept_no').drop_duplicates(['k','y','q','t'],keep='last');f['x']=f.y*4+f.q-1
# 접수일: 사업보고서가 몇 년 뒤 정정된 것은 원래 마감일로 보지 않고 그대로(늦게) 쓴다 — 단 1년 넘게 늦으면 마감일+30일
dl={1:(0,515),2:(0,814),3:(0,1114),4:(1,331)};due=f.y*10000+f.q.map(lambda q:dl[q][1])+f.q.map(lambda q:dl[q][0]*10000);late=f.rd-due;print('늦은 접수(1년↑)',(late>10000).mean(),'중앙',late.median());f['rd']=np.where((late>10000)|f.rd.isna(),due+100,f.rd)
pv=lambda t,c:f[f.t==t].pivot_table(index='k',columns='x',values=c,aggfunc='last')
xs=range(2015*4,2026*4+4);rd=f.pivot_table(index='k',columns='x',values='rd',aggfunc='max').reindex(columns=xs);KK=rd.index
g=lambda t,c:pv(t,c).reindex(index=KK,columns=xs)
def flow(t):
    a,add,pq,pa=g(t,'thstrm_amount'),g(t,'thstrm_add_amount'),g(t,'frmtrm_q_amount'),g(t,'frmtrm_add_amount');fa=g(t,'frmtrm_amount');q=pd.DataFrame(np.nan,KK,xs);p=q.copy();ttm=q.copy()
    for x in xs:
        if x%4<3:
            q[x]=a[x];p[x]=pq[x].where(pq[x].notna(),np.nan)
        else:
            c3=add[x-1] if x-1 in add else np.nan;q[x]=a[x]-c3
            pc=pa[x-1] if x-1 in pa else np.nan;p[x]=fa[x]-pc
    for x in xs:   # 최근 4분기 = 작년 1년 + 올해 누적 - 작년 같은 누적
        if x%4==3: ttm[x]=a[x]
        else:
            py=x-x%4-1;yr=a[py] if py in a.columns else np.nan;cu=add[x].where(add[x].notna(),a[x] if x%4==0 else np.nan);pv_=pa[x].where(pa[x].notna(),pq[x] if x%4==0 else np.nan)
            if py not in a.columns: continue
            ttm[x]=yr+cu-pv_
    return q,p,ttm
S,O,Nn,G=(flow(t) for t in('s','o','n','g'));cf=g('c','thstrm_amount');cfp=g('c','frmtrm_amount');cfa=g('c','frmtrm_add_amount')
CT=pd.DataFrame(np.nan,KK,xs)
for x in xs:
    if x%4==3: CT[x]=cf[x]
    elif x-x%4-1 in cf.columns and x-4 in cf.columns: CT[x]=cf[x-x%4-1]+cf[x]-cf[x-4]
EQ,AS,LI=(g(t,'thstrm_amount') for t in('q','a','l'))
print('삼성전자 TTM 영업이익(조)',(O[2].loc['005930']/1e12).round(1).to_dict())
m=pd.DataFrame(P['m']).ffill().to_numpy()*1e8
names=['EY','OY','GA','SP','BP','CP','ROE','OPM','LEV','dO','dS','gO','gOt','acc','turn','n2','oA','dN'];X=np.full((len(E),len(K),len(names)),np.nan,np.float32);AV=np.zeros(U.shape,bool)
V=lambda d:d.to_numpy(float);s0,o0,n0=V(S[0]),V(O[0]),V(Nn[0]);sp,op,np_=V(S[1]),V(O[1]),V(Nn[1]);st,ot,nt,gt,ct_=V(S[2]),V(O[2]),V(Nn[2]),V(G[2]),V(CT);eq,as_,li=V(EQ),V(AS),V(LI);RD=V(rd);xa=np.array(list(xs));jj=np.array([ix[k] for k in KK])
with np.errstate(all='ignore'):
  for i,e in enumerate(E):
    d=D[e]
    if d<20160101: continue
    av=RD<=d;q=np.where(av.any(1),av.shape[1]-1-np.argmax(av[:,::-1],1),-1);r=np.arange(len(KK));ok=q>=0
    y4=d//10000*4+(d//100%100-1)//3;ok&=(y4-xa[np.maximum(q,0)])<=3   # 오래된 실적은 안 씀
    t=lambda A,b=0:np.where(ok&(q-b>=0),A[r,np.maximum(q-b,0)],np.nan)
    M=m[e,jj];a=t(as_);v=[t(nt)/M,t(ot)/M,t(gt)/a,t(st)/M,t(eq)/M,t(ct_)/M,t(nt)/t(eq),t(ot)/t(st),t(li)/t(eq),(t(o0)-t(op))/M,t(s0)/t(sp)-1,(t(o0)-t(op))/np.abs(t(op)),(t(ot)-t(ot,4))/np.abs(t(ot,4)),(t(o0)-t(op))/M-(t(o0,1)-t(op,1))/M,((t(o0)>0)&(t(op)<=0)).astype(float),t(n0)/M,t(ot)/a,(t(n0)-t(np_))/M]
    X[i,jj]=np.stack([np.where(ok,z,np.nan) for z in v],-1);AV[i,jj]=ok&np.isfinite(t(ot))
# 재무가 없는 폐지 회사: 그 주에 시총이 가장 비슷한 살아 있는 회사 것을 빌린다(폐지 회사를 유리하게 빼지 않으려고)
rng=np.random.default_rng(0);b=0
for i,e in enumerate(E):
    if D[e]<20160401: continue
    z=np.flatnonzero(U[i]&~AV[i]&(last<T-1));L=np.flatnonzero(U[i]&AV[i]);
    if not len(L): continue
    L=L[np.argsort(m[e,L])];p=np.searchsorted(m[e,L],m[e,z]);p=np.clip(p+rng.integers(-5,6,len(z)),0,len(L)-1);X[i,z]=X[i,L[p]];b+=len(z)
print('빌린 칸',b,'전체',U[D[E]>=20160401].sum());np.savez('X2.npz',X=X,names=names,AV=AV)
