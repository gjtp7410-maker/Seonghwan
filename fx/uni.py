import numpy as np,pandas as pd
P=np.load('P.npz');D=P['D'];F=np.load('F.npz');E,U=F['ends'],F['U'];X=F['X'];X2=np.load('X2.npz');nm=list(F['names'])+list(X2['names']);R=np.load('pay.npz');w,k=R['w'],R['k']
def go(y0,y1,nms,tg='s10_tr30_arm20',tg2='s10_ma120'):
    s=(D[E[w]]>=y0)&(D[E[w]]<=y1);W,Kk=w[s],k[s];r=np.clip(R[tg][s],-1,3);r2=np.clip(R[tg2][s],-1,3);out=[]
    for n in nms:
        i=nm.index(n);v=X[W,Kk,i] if i<X.shape[2] else X2['X'][W,Kk,i-X.shape[2]];d=pd.DataFrame(dict(w=W,v=v,r=r,r2=r2)).replace([np.inf,-np.inf],np.nan).dropna();d['q']=d.groupby('w').v.rank(pct=True);b=pd.cut(d.q,[0,.05,.2,.4,.6,.8,.95,1],labels=False);out.append([n]+(d.groupby(b).r.mean()*100).round(1).tolist()+[round(d.r2[b==6].mean()*100,1),round(d.r2[b==0].mean()*100,1)])
    return pd.DataFrame(out,columns=['이름','~5%','~20','~40','~60','~80','~95','위5%','ma120 위5','ma120 아래5']).to_string(index=False)
if __name__=='__main__':
    print('실적 2017-04~2022');print(go(20170401,20221231,list(X2['names'])));print('가격 2006~2022');print(go(20060101,20221231,list(F['names'])))
