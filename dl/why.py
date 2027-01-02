from sig import *
Q=dict(zip(np.load('/tmp/cl/m.npz')['K'],np.load('/tmp/cl/m.npz')['Q']));R=pickle.load(open('R.pkl','rb'));from collections import Counter;X=Counter()
for f,i in((4,2),(6,4)):
    for p in json.load(open(f'/home/claude/seonghwan/mine{f}_seed.json')):
        day=20000000+p['s']
        if any(y[0]==day and y[i] for y in R[p['t']]): continue
        d,mc,hal=load(p['t']);key=d.index.strftime('%Y%m%d').astype(int).to_numpy();t=np.flatnonzero(key==day)
        if not len(t): X['날짜 없음']+=1;continue
        t=t[0];g_=np.searchsorted(GD,day);j=np.flatnonzero(RSK==p['t'])[0];c=d.close.to_numpy();h=d.high.to_numpy();l=d.low.to_numpy();C=pd.Series(c[:t+1]);a=((pd.Series(true_range(h[:t+1],l[:t+1],c[:t+1]))/C).tail(14).mean()*100)
        v=dict(cap=mc[t]>=5000,rs=RS[g_,j]>=80,atr=a<7,tie=(C.tail(15).max()/C.tail(15).min()-1)*100>=3,own=OW[g_,int(Q[p['t']][:6]=='KOSDAQ')],br=BR[g_]>=40,r1=(c[t]/c[t-1]-1)*100<5,ma=(c[t]/C.tail(120).mean()-1)*100<=15)
        bad=[n for n,q in v.items() if not q];X[(f,)+tuple(bad or ['차트·이론'])]+=1
        if bad: print(f,p['n'],p['s'],bad,round(mc[t]),RS[g_,j],round(BR[g_],1),round((c[t]/C.tail(120).mean()-1)*100,1))
        else: print(f,p['n'],p['s'],'차트·이론',[y for y in R[p['t']] if abs(y[0]-day)<8])
print(X)
