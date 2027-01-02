import pickle,numpy as np
from collections import Counter
o=pickle.load(open('old.pkl','rb'));RA=pickle.load(open('RA.pkl','rb'));idx={(c,d):i for i,(c,d) in enumerate(zip(o['code'],o['day']))}
import sys;sys.argv=['x']
exec(open('/tmp/dl/simA.py').read().split("CS=sorted")[0])
dl=set(json.load(open('/tmp/all/dl.json')))
for n,m in(('최종',2),('보조1',3),('보조2',4)):
    S=o['S'][n];new={(c,q[0]) for c in RA for q in RA[c] if q[m] and c not in dl and q[0]>=20170401};old={(c,d) for c,d,f in zip(o['code'],o['day'],S['chart']&S['all']&(S['th']>=5)) if f}
    X=Counter();ex={}
    for k_ in new-old:
        i=idx.get(k_);w='후보에 없음' if i is None else '|'.join([a for a,f in(('차트',S['chart'][i]),('공통조건',S['all'][i]),('이론',S['th'][i]>=5)) if not f]);X[w]+=1;ex.setdefault(w,[]).append((N_.get(k_[0]),k_[1]))
    print(n,'새것',len(new),'예전',len(old),'둘 다',len(new&old),'| 새것만',dict(X));[print('   ',w,[(str(a),b) for a,b in sorted(v,key=lambda z:z[1])[::max(1,len(v)//10)]]) for w,v in ex.items()]
    ol=set((c,d) for c,d,f in zip(o['code'],o['day'],o['m'][n]) if f);nl={k_ for k_ in new if lucky(*k_)};b=new&old;print('    둘 다인데 운만 다른 것: 예전만',sum(k_ in ol and k_ not in nl for k_ in b),'새것만',sum(k_ not in ol and k_ in nl for k_ in b),[(str(N_.get(c)),d) for c,d in sorted(b) if ((c,d) in ol)!=((c,d) in nl)][:12])
    print('    예전만',len(old-new),sorted([(str(N_.get(c)),d) for c,d in old-new],key=lambda z:z[1])[::max(1,len(old-new)//12)])
