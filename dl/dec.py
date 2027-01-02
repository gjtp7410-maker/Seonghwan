exec(open('/tmp/dl/simA.py').read())
from sigA import RS as RSm,BR as BRm,GD,RSK,OW,true_range
Zm=np.load('/tmp/cl/m.npz',allow_pickle=True);Q=dict(zip(Zm['K'],Zm['Q'])) if 'Q' in Zm.files else {}
from collections import Counter
pos=lambda day:int(np.searchsorted(D,day))
FN={'TOP5':('mine4_seed.json',2),'보조1':('mine5_seed.json',3),'보조2':('mine6_seed.json',4)}
def why(c,day):
    d,mc,hal=load(c);key=d.index.strftime('%Y%m%d').astype(int).to_numpy();t=np.flatnonzero(key==day)
    if not len(t): return ['날짜없음'],0
    t=t[0];g_=np.searchsorted(GD,day);jj=np.flatnonzero(RSK==c)[0];cl,h,l=(d[x].to_numpy() for x in('close','high','low'));C_=pd.Series(cl[:t+1]);a=((pd.Series(true_range(h[:t+1],l[:t+1],cl[:t+1]))/C_).tail(14).mean()*100)
    v=dict(시총=mc[t]>=5000,RS=RSm[g_,jj]>=80,폭=a<7,묶=(C_.tail(15).max()/C_.tail(15).min()-1)*100>=3,지수=bool(OW[g_,int(str(Q.get(c,''))[:6]=='KOSDAQ')]),시장폭=BRm[g_]>=40,급등=(cl[t]/cl[t-1]-1)*100<5,이격=(cl[t]/C_.tail(120).mean()-1)*100<=15,운=lucky(c,day))
    return [n for n,q in v.items() if not q] or ['차트·이론'],mc[t]
for nm,(f,m) in FN.items():
    J=json.load(open('/home/claude/seonghwan/'+f));s=MD[nm][1]
    if nm=='TOP5': print(J[0])
    new={(c,q[0]) for c in CS for q in R[c] if q[m]}
    old=[];X=Counter();keep=[];capbad=[];miss=[]
    for p in J:
        day=20000000+p['s'];c=p['t'];w,mc=why(c,day)
        if c not in IX: X['코드없음(시총 미달)']+=1;capbad.append((p['n'],p['s'],p.get('p'),round(mc)));continue
        e=(pos(day),0.,IX[c]);old.append(e)
        if (c,day) in new and lucky(c,day): X['그대로']+=1;keep.append(e)
        elif '시총' in w: X['시총']+=1;capbad.append((p['n'],p['s'],p.get('p'),round(mc)))
        else: X['|'.join(w)]+=1;keep.append(e);miss.append((p['n'],p['s'],p.get('p'),w))
    print('==',nm,len(J),dict(X));print(' 시총 탈락',capbad);print(' 그밖',miss[:25])
    for t_,L_ in(('예전 산 것만 그대로',old),('예전-시총 미달 뺌',keep)):
        r=run(sorted(L_),s);print(f"   {t_}: 연 {r['c']:+.1f} 하락 {r['m']:.1f} {r['n']}번 {r['w']}승")
    a=sig(m);r=run(a,s);od={(p['t'],20000000+p['s']) for p in J}
    ex=[(str(N_.get(CS[int(x[0])])),int(D[int(x[1])]),round(float(x[3])*100,1)) for x in r['tr'] if (CS[int(x[0])],int(D[int(x[1])])) not in od and (CS[int(x[0])],int(D[int(x[1])-1])) not in od];print(' 새로 들어온 매매',len(ex),ex[:45])
