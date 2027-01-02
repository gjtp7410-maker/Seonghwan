exec(open('/tmp/dl/simA.py').read())
from sigA import *
Q=dict(zip(np.load('/tmp/cl/m.npz')['K'],np.load('/tmp/cl/m.npz')['Q']))
print('안랩 결과',R.get('053800'),'케어젠',R.get('214370'),'아세아시멘트',R.get('183190'))
for c,day in(('053800',20260918),('214370',20171201),('183190',20220420),('000660',20190911)):
    d,mc,hal=load(c);key=d.index.strftime('%Y%m%d').astype(int).to_numpy();print(c,N_.get(c),len(key),key[[0,-1]]);tt=np.searchsorted(key,day)
    j=np.flatnonzero(RSK==c)[0];cl=d.close.to_numpy();h=d.high.to_numpy();l=d.low.to_numpy()
    for t in range(tt-3,tt+2):
        g_=np.searchsorted(GD,key[t]);C_=pd.Series(cl[:t+1]);a=((pd.Series(true_range(h[:t+1],l[:t+1],cl[:t+1]))/C_).tail(14).mean()*100)
        D5=d.iloc[max(0,t-499):t+1];W,pw=grp(d.iloc[:t+1],'W');M,pm=grp(d.iloc[:t+1],'M');m_=M.drop(columns='n0').tail(120);mcol=sqzmom(m_['high'].to_numpy(),m_['low'].to_numpy(),m_['close'].to_numpy())[1][-1];w=W.drop(columns='n0').tail(200);w.index=w.index.to_timestamp(how='end').normalize();stw=supertrend(*(w[x].to_numpy() for x in('high','low','close')))[0][-1];S,_=supertrend(*(D5[x].to_numpy() for x in('high','low','close')));ag=len(S)-1-np.flatnonzero(S!=S[-1])[-1]-1
        T=mine._theory(theory.fields(D5).get('이론'));print(key[t],'RS',RS[g_,j],'폭',round(a,1),'묶',round((C_.tail(15).max()/C_.tail(15).min()-1)*100,1),'지수',OW[g_],'시장',round(BR[g_],1),'1일',round((cl[t]/cl[t-1]-1)*100,1),'120',round((cl[t]/C_.tail(120).mean()-1)*100,1),'시총',round(mc[t]),'월SQZ',mcol,'주ST',stw,'일ST',S[-1],ag,'주나이',mine.week_age(D5,w,16),T)
