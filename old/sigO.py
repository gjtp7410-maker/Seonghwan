"""상장폐지 회사의 매수 신호를 카드 코드(mine·indicators·theory·score)로 하루씩 계산한다"""
import sys,json,warnings,pickle;warnings.filterwarnings('ignore');sys.path[:0]=['/home/claude/seonghwan','/tmp/all']
import numpy as np,pandas as pd;from multiprocessing import Pool
import mine,theory;from indicators import supertrend,sqzmom,true_range
z=dict(np.load('/tmp/old/x_old.npz'));k=z['k']
def load(code):
    i=np.flatnonzero(k==code);o,h,l,c,r,v,m=(z[x][i] for x in 'ohlcrvm');d=z['d'][i];pc=np.r_[np.nan,c[:-1]];lr=np.log1p(np.nan_to_num(r)/100);q=np.log(c/pc);lr=np.where(np.abs(q-lr)<.0002,q,lr);lr[0]=0
    a=np.exp(np.cumsum(lr));a*=c[-1]/a[-1];f=a/c;hal=~(o>0);O=np.where(hal,a,o*f);H=np.where(hal,a,h*f);L=np.where(hal,a,l*f)
    return pd.DataFrame(dict(open=O,high=H,low=L,close=a,volume=v/f),index=pd.to_datetime(d.astype(str))),m/1e8,hal
B={}
if __name__!='__mp__':
    g=dict(np.load('/tmp/old/g_old.npz'));GD=g['d'];RSK=g['k'].astype(str);RS=g['rs'];BR=g['ba'];OW=g['ow']  # 날짜, 종목, RS점수, 시장폭, [코스피,코스닥] 60일선 위
def grp(d,per):
    p=d.index.to_period('W-SUN' if per=='W' else 'M');g_=d.groupby(p);w=g_.agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'));w['n0']=g_.size().cumsum()-g_.size();return w,p
def run(a):
    code,qd=a;d,mc,hal=load(code);key=d.index.strftime('%Y%m%d').astype(int).to_numpy();jr=np.flatnonzero(RSK==code);out=[]
    if not len(jr): return code,out
    rs=pd.Series(RS[:,jr[0]],index=GD).reindex(key).to_numpy();br=pd.Series(BR,index=GD).reindex(key).to_numpy();ow=pd.Series(OW[:,int(qd)].astype(float),index=GD).reindex(key).to_numpy()
    c,h,l=(d[x].to_numpy() for x in('close','high','low'));C=pd.Series(c);ma=C.rolling(120).mean().to_numpy();tr=true_range(h,l,c);atr=(pd.Series(tr/c).rolling(14).mean()*100).to_numpy();tie=((C.rolling(15).max()/C.rolling(15).min()-1)*100).to_numpy();r1=(C/C.shift(1)-1).to_numpy()*100
    ok=(mc>=5000)&(rs>=80)&(atr<7)&(tie>=3)&(ow==1)&(br>=40)&(r1<5)&((c/ma-1)*100<=15)&(key>=20070101)&~hal
    W,pw=grp(d,'W');M,pm=grp(d,'M');wi=pd.Series(np.arange(len(W)),index=W.index).reindex(pw).to_numpy();mi=pd.Series(np.arange(len(M)),index=M.index).reindex(pm).to_numpy()
    def part(X,i0,t,n):
        s=int(X['n0'].iloc[i0]);x=X.iloc[max(0,i0-n+1):i0+1].drop(columns='n0').copy();x.iloc[-1]=[d['open'].iloc[s],h[s:t+1].max(),l[s:t+1].min(),c[t],d['volume'].iloc[s:t+1].sum()];x.index=[y.end_time.normalize() for y in x.index[:-1]]+[d.index[t]];return x
    for t in np.flatnonzero(ok):
        D5=d.iloc[max(0,t-499):t+1]
        m_=part(M,mi[t],t,120);mcol=sqzmom(m_['high'].to_numpy(),m_['low'].to_numpy(),m_['close'].to_numpy())[1][-1] if len(m_)>=15 else 0
        if mcol in(0,): mcol=np.nan
        w3=part(W,wi[t],t,301);w=w3.tail(200);stw=np.nan
        if len(w)>=22: stw=supertrend(*(w[x].to_numpy() for x in('high','low','close')))[0][-1]
        S,_=supertrend(*(D5[x].to_numpy() for x in('high','low','close')));ag=len(S)-1-np.flatnonzero(S!=S[-1])[-1]-1 if (S!=S[-1]).any() else 999
        six=mine.aux(D5,w3,m_,stw,mcol)
        A=mcol==2 and stw==1 and S[-1]==1 and ag<=14 and mine.week_age(D5,w,16)<=15
        E5=six=='111111';E6=six[4]=='1' and mcol==2
        if not(A or E5 or E6): continue
        T=mine._theory(theory.fields(D5).get('이론'));f=lambda q,i,v:q in T and T[q][i]==v
        n=sum((f('매물대',0,1),f('와이코프',1,2),f('단계',1,1),f('갠',0,1),f('캔들',1,0),f('패턴',1,0),f('하모닉',1,0)))
        if n>=5: out.append((int(key[t]),float(rs[t]),int(A),int(E5),int(E6)))
    return code,out
