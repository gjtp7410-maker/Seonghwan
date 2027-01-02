import pickle,numpy as np,sys,os,json
sys.path[:0]=['/home/claude/seonghwan'];os.chdir('/tmp/dl')
from sigA import load,k
j=json.load(open('/home/claude/artifact/data/kr.json'));c=j['columns'];cr={r[0 if c[0]=='티커' else c.index('티커')]:r[c.index('종가')] for r in j['data']}
ks=sorted(set(k));a=[]
for x in ks[:]:
    if x in cr and cr[x]:
        i=np.flatnonzero(k==x)
        from sigA import z
        if z['d'][i[-1]]==20261230: a.append((x,cr[x],float(z['c'][i[-1]])))
b=np.array([(p,q) for _,p,q in a]);print(len(a),'같음',(np.abs(b[:,0]/b[:,1]-1)<1e-4).mean());print([v for v in a if abs(v[1]/v[2]-1)>1e-4][:8])
# 예전 자료와 해마다 하루 수익률 비교
Gp=pickle.load(open('G.pkl','rb'));K=list(Gp['K']);r=Gp['G']['r1'];dy=Gp['dy'];H={}
rng=np.random.default_rng(0)
for x in rng.choice([v for v in ks if v in K],150,replace=False):
    d,mc,hal=load(x);key=d.index.strftime('%Y%m%d').astype(int).to_numpy();v=(d.close/d.close.shift(1)-1).to_numpy()*100;p=np.searchsorted(key,dy);p=np.minimum(p,len(key)-1);ok=key[p]==dy;q=np.abs(v[p]-r[:,K.index(x)]);
    for y in range(2017,2027): m=ok&(dy//10000==y)&~np.isnan(q);H.setdefault(y,[]).append((m.sum(),(q[m]>.05).sum(),q[m].sum()))
for y,v in H.items(): v=np.array(v).sum(0);print(y,int(v[0]),'다른 날',round(v[1]/v[0]*100,1),'%','평균 차이',round(v[2]/v[0],3))
