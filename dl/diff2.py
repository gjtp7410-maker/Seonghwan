import pickle,numpy as np,json
from collections import Counter
o=pickle.load(open('old.pkl','rb'));Gp=pickle.load(open('G.pkl','rb'));G=Gp['G'];dy=Gp['dy'];K=list(Gp['K']);have={(c,d) for c,d in zip(o['code'],o['day'])}
RA=pickle.load(open('RA.pkl','rb'));g=dict(np.load('g.npz'));GD=g['d'];RK=list(g['k'].astype(str));Z=np.load('/tmp/cl/m.npz');N=dict(zip(Z['K'],Z['N']))
dl=set(json.load(open('/tmp/all/dl.json')))
for m in(2,3,4):
    X=Counter();rows=[]
    for c in RA:
        if c in dl: continue
        for q in RA[c]:
            if not q[m] or q[0]<20170417 or (c,q[0]) in have: continue
            if c not in K: X['예전 목록에 없는 종목']+=1;continue
            i=np.searchsorted(dy,q[0]);j=K.index(c);a=[]
            if not G['rs'][i,j]>=80: a.append('RS')
            if not G['br'][i]>=40: a.append('시장폭')
            if not G['cap'][i,j]>=5000: a.append('시총')
            if not G['atr'][i,j]<7: a.append('폭')
            if not G['tie'][i,j]>=3: a.append('묶임')
            X['|'.join(a) or '다른 이유']+=1;rows.append((str(N.get(c)),q[0],'|'.join(a),'RS 새',q[1],'예전',round(float(G['rs'][i,j]),1),'시총',round(float(G['cap'][i,j])),'폭',round(float(G['br'][i]),1),round(float(g['ba'][np.searchsorted(GD,q[0])]),1)))
    print(m,dict(X));[print('  ',r) for r in rows[::max(1,len(rows)//12)]]
