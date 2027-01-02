exec(open('/tmp/dl/simA.py').read())
J=json.load(open('/home/claude/seonghwan/mine4_seed.json'));s=MD['TOP5'][1]
e=[(P_[20000000+p['s']],0.,IX[p['t']]) for p in J if p['t'] in IX];r=run(sorted(e),s);tr={(CS[int(x[0])],int(D[int(x[1])])):x for x in r['tr']};print(r['c'],r['m'])
for p in sorted(J,key=lambda p:p['s']):
    x=next((v for k_,v in tr.items() if k_[0]==p['t'] and abs(k_[1]-20000000-p['b'])<4),None)
    print(p['n'],p['b'],p.get('q') or p.get('x'),p['r'],'| 새',None if x is None else (D[int(x[1])],D[int(min(x[2],T-1))],round(float(x[3])*100,1)))
