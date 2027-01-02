from sig import *
Q=dict(zip(np.load('/tmp/cl/m.npz')['K'],np.load('/tmp/cl/m.npz')['Q']))
L=json.load(open('/tmp/all/dl.json'));V=json.load(open('/tmp/all/tr.json'))
with Pool(2) as p: R=dict(p.imap_unordered(run,[(c,Q.get(c,'')[:6]=='KOSDAQ') for c in L+V]))
pickle.dump(R,open('R.pkl','wb'));N=dict(zip(np.load('/tmp/cl/m.npz')['K'],np.load('/tmp/cl/m.npz')['N']))
for c in L:
    x=R[c]
    if x: print(c,N[c],'TOP5',[y[0] for y in x if y[2]][:12],'보1',[y[0] for y in x if y[3]][:8],'보2',[y[0] for y in x if y[4]][:12])
for f,i in((4,2),(5,3),(6,4)):
    S=json.load(open(f'/home/claude/seonghwan/mine{f}_seed.json'));h=[any(y[0]==20000000+p['s'] and y[i] for y in R[p['t']]) for p in S];print('검산 mine',f,sum(h),'/',len(S),'빠진 것',[(p['n'],p['s']) for p,a in zip(S,h) if not a][:20])
