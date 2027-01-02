exec(open('/tmp/dl/simC.py').read())
dl=set(json.load(open('/tmp/all/dl.json')))
print('신호 낸 폐지 회사:')
for c in sorted(dl&set(CS)):
    for m in (2,3,4):
        ds=[q[0] for q in R[c] if q[m] and q[0]>=20170417]
        if ds: print(' ',c,N_.get(c),{2:'TOP5',3:'보조1',4:'보조2'}[m],len(ds),'일',ds[0],ds[-1],'운',[lucky(c,x) for x in (ds[0],ds[-1])])
res={}
for nm,(m,s) in MD.items():
    print('==',nm)
    show('상장 회사만',m,s,keep=lambda c:c not in dl)
    res[nm]=show('폐지 포함',m,s)
    show('폐지 전부 운 통과',m,s,use=lambda c,d:True if c in dl else lucky(c,d))
    t=res[nm]['tr'];x=[(N_.get(CS[int(a[0])]),CS[int(a[0])],[round(float(v),3) for v in a[1:]]) for a in t if CS[int(a[0])] in dl];print('   실제로 산 폐지 회사',x)
pickle.dump({k:v['tr'] for k,v in res.items()},open('/tmp/dl/trC.pkl','wb'));pickle.dump(CS,open('/tmp/dl/CSC.pkl','wb'))
