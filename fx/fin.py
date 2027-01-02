import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/tmp/fx/t8.py').read())
T5=B['o']['TOP5'];Sw=np.where(W,S,np.nan);o=order(Sw,120);r=full(o,**X);z=ov(r);m=z[i5:];e=ze[i5:]
for n,x in (('M운',m),('TOP5→ETF',lay(T5,e)),('TOP5→M.5:ETF.5',lay(T5,.5*m+.5*e)),('TOP5→M→ETF',lay(T5,m))): rep(n,x);print('   최근 6달 %+.0f%%'%((np.prod(1+x[-123:])-1)*100))
t=r['tr'];g=t[:,1]>=np.searchsorted(D,20170417);top=t[g][np.argsort(-t[g][:,3])][:5,0].astype(int);sk=np.zeros(N,np.uint8);sk[top]=1;x=ov(full(o,skip=sk,**X))[i5:];rep('M 상위5 빼고',x);rep(' 세 겹(.5)',lay(T5,.5*x+.5*e))
h=[]
for i in range(20): x=ov(full(o,skip=(np.random.default_rng(i).random(N)<.5).astype(np.uint8),**X))[i5:];h.append(st(np.cumprod(1+lay(T5,.5*x+.5*e)))+st(np.cumprod(1+x)))
print('M 종목 절반만: 세 겹',np.median(h,0).round(1),'최저',np.min(h,0).round(1))
# TOP5도 절반
import subprocess
# 지금 상태
i=len(E)-1;t=E[i];print('지금',D[t],'코스피 200일선 위',bool(MKT['K200'][t]),'시장폭 %.0f%%'%(b60[t]*100),'살 수 있음',bool(MKT['K200+폭'][t]))
pk=[int(j) for j in o[0][i][:12] if j>=0];q=feat('dS')
print([(N_[j],K[j],'매출 %+.0f%%'%(q[i,j]*100),'고점 %.0f%%'%(feat('hi250')[i,j]*100),'1년 %+.0f%%'%(feat('r250')[i,j]*100)) for j in pk]);op=r['tr'][r['tr'][:,2]<0];print('들고 있는 것',[(N_[int(a[0])],int(D[int(a[1])]),round(a[3]*100)) for a in op])
for k in range(8,0,-1): tt=E[-k];print(D[tt],bool(MKT['K200'][tt]),round(b60[tt]*100),end=' | ')
