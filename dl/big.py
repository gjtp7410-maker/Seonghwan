exec(open('/tmp/dl/simC.py').read())
for nm,f in(('보조1','mine5_seed.json'),('보조2','mine6_seed.json'),('TOP5','mine4_seed.json')):
    m,s=MD[nm];J=json.load(open('/home/claude/seonghwan/'+f));r=run(sig(m),s);N=[(CS[int(x[0])],int(D[int(x[1])]),round(float(x[3])*100)) for x in r['tr']]
    print('==',nm,'예전 큰 것:');
    for p in sorted(J,key=lambda p:-p['r'])[:9]:
        near=[(a,b) for c,a,b in N if c==p['t'] and abs(a-20000000-p['b'])<100];sg_=[q for q in R.get(p['t'],[]) if abs(q[0]-20000000-p['s'])<12];print('  ',p['n'],p['b'],p['r'],'| 새 매매',near,'신호',[(q[0],q[1],q[m]) for q in sg_][:5])
    print('   새 큰 것:',[(str(N_.get(c)),a,b) for c,a,b in sorted(N,key=lambda x:-x[2])[:9]])
