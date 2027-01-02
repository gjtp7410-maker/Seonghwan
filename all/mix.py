src=open('m4.py').read().split("for n,sc in SC.items()")[0];exec(src)
import pickle
d5,E5=pickle.load(open('/tmp/dl/eqs.pkl','rb'));Q={k:v/v[0] for k,v in E5.items()}
def put(n,r):
    e=np.asarray(r[0]);Q[n]=e/e[0] if len(e)==len(d5) else print('길이',n,len(e))
sc=SC['고가+12달 함께']
put('모멘텀400 10종목',rank(sc,big=400));put('모멘텀400 20종목',rank(sc,big=400,n=20));put('모멘텀400 10 지수200일선',rank(sc,big=400,idx=True));put('모멘텀400 20 지수200일선',rank(sc,big=400,n=20,idx=True))
for f,ns in(('m5.pkl',['리버모어 피벗','리버모어 피벗 200일선']),('m6.pkl',['일목 구름+돌파(장 좋을때)']),('m7.pkl',['BNF 일주일 안','BNF 거래대금 300위']),('m2.pkl',['오닐','쿨라매기']),('m3.pkl',None)):
    S=pickle.load(open(f,'rb'))
    for n in (ns or list(S)[:2]): put(n,port(S[n],risk=.01,cap=.2,slots=10))
i=np.searchsorted(D,d5[0]);k=KC[i:i+len(d5)];k=pd.Series(k).ffill().to_numpy();u=np.r_[False,UP[i:i+len(d5)][:-1]];r=np.r_[0,k[1:]/k[:-1]-1];Q['코스피']=k/k[0];Q['코스피 200일선']=np.cumprod(1+r*u)
R={n:np.r_[0,e[1:]/e[:-1]-1] for n,e in Q.items()};mo=d5//100;cut=np.searchsorted(d5,20230101)
def st(r):
    e=np.cumprod(1+r);return (e[-1]**(246/len(e))-1)*100,(e/np.maximum.accumulate(np.maximum(e,1))-1).min()*100
def mix(ws):
    ns=list(ws);w0=np.array([ws[n] for n in ns]);w=w0.copy();o=[]
    for t in range(len(d5)):
        if t and mo[t]!=mo[t-1]: w=w0*w.sum()
        v=w*(1+np.array([R[n][t] for n in ns]));o.append(v.sum()/w.sum()-1);w=v
    return np.array(o)
f=lambda r:f"{st(r)[0]:+6.1f}/{st(r)[1]:6.1f} | ~22 {st(r[:cut])[0]:+6.1f}/{st(r[:cut])[1]:6.1f} | 23~ {st(r[cut:])[0]:+6.1f}/{st(r[cut:])[1]:6.1f}"
mr=lambda r:pd.Series(1+r).groupby(mo).prod()-1
for n in Q: print(f"{n:22s} {f(R[n])} | 달 상관 {np.corrcoef(mr(R['TOP5']),mr(R[n]))[0,1]:.2f}")
print('--- 섞기(달마다 비율 맞춤)')
for n in Q:
    if n=='TOP5': continue
    print(f"TOP5 70 + {n} 30: {f(mix({'TOP5':.7,n:.3}))}   50/50: {f(mix({'TOP5':.5,n:.5}))}")
print('TOP5+보조1+보조2',f(mix({'TOP5':1/3,'보조1':1/3,'보조2':1/3})))
pickle.dump((d5,Q),open('Q.pkl','wb'))
