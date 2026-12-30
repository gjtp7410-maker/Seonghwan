import sys;sys.argv=["x","us-0-1"];import mx,lab,model,numpy as np,pandas as pd
AG={"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
def chk(key,H):
    mx.M=key;mx.CR=key=="crypto";mx.YR=365 if mx.CR else 252;tot=bad=0;B={};w0=210 if mx.CR else 260;jt=0;jb=0
    for k,d in H.items():
        z=mx.work((k,d))
        if not isinstance(z,tuple) or z[2] is None: print(k,z if isinstance(z,str) else None);continue
        d=d[(d[["open","high","low","close"]]>0).all(axis=1)];d=d[~d.index.duplicated()].sort_index().astype(float);F,G,I=z[2],z[3][0],z[3][1];E=dict(zip(z[4][0],z[4][1]));n=len(F);S=set(range(max(5,n-900),n-1,53))|set(list(E)[-25:])
        for i in sorted(S):
            t=i+w0;x=d.iloc[:t+1];W=x.groupby(x.index.to_period("W-SUN")).agg(AG);W.index=W.index.start_time;s=model.raw(x.tail(499 if mx.CR else 502),W.tail(200 if mx.CR else 260),key)
            if not s: continue
            a,th=s["최종값"].split("|");v=[float(q) for q in a.split(",")];T,sw=I[i,0],I[i,1];ad,aw=I[i,6],I[i,7]
            cap=16 if key=="us" else 61;c=F[i,1]
            P={"일봉":(v[0] if v[0]<120 else 120)==(ad if T==1 else -1),"주봉":(v[1]==min(aw,cap)) if T==1 else v[1]==-1,"하루폭":abs(v[3]-G[i,0])<.05*max(1,v[3]*.05),"묶임":abs(v[4]-G[i,1])<.02*max(1,v[4]),"120":abs(v[5]-(c/F[i,3]-1)*100)<.05,"60":abs(v[6]-(c/F[i,2]-1)*100)<.05,"대금":abs(np.log10(max(v[7]*1e6,1))-G[i,2])<.02}
            tot+=1
            for q,o in P.items():
                if not o: B.setdefault(q,[]).append((k,str(d.index[t])[:10],v[:8],int(ad),int(aw),int(T)))
            if i in E:
                q=E[i];J="".join("-" if y is None else str(int(y)) for y in (q[4]==1 if q[4]==q[4] else None,q[13]==2 if q[13]==q[13] else None,q[10+1]==1 if q[11]==q[11] else None,q[16]==1 if q[16]==q[16] else None,q[1]==0 if q[1]==q[1] else None,q[3]==0 if q[3]==q[3] else None,q[15]==0 if q[15]==q[15] else None));jt+=1
                if J!=th: jb+=1;B.setdefault("이론",[]).append((k,str(d.index[t])[:10],J,th))
    print(key,"확인",tot,"이론",jt,"틀림",{q:(len(o),o[:3]) for q,o in B.items()})
mx.M="us";mx.B_=80;mx.A=3;chk("us",mx.us())
mx.A,mx.B_=0,14;chk("crypto",mx.crypto())
