exec(open('/tmp/dl/simC.py').read())
from sigB import *
def six(c,day,n=3):
    d,mc,hal=load(c);key=d.index.strftime('%Y%m%d').astype(int).to_numpy();tt=np.searchsorted(key,day)
    for t in range(tt-n,tt+1):
        D5=d.iloc[max(0,t-499):t+1];W,_=grp(d.iloc[:t+1],'W');M,_=grp(d.iloc[:t+1],'M');fx=lambda X,n_:(lambda x:(x.__setattr__('index',x.index.to_timestamp(how='end').normalize()),x)[1])(X.drop(columns='n0').tail(n_).copy())
        m_=fx(M,120);w3=fx(W,301);mcol=sqzmom(m_['high'].to_numpy(),m_['low'].to_numpy(),m_['close'].to_numpy())[1][-1];w=w3.tail(200);stw=supertrend(*(w[x].to_numpy() for x in('high','low','close')))[0][-1]
        print(N_.get(c),key[t],'여섯',mine.aux(D5,w3,m_,stw,mcol),'300주 대신 200주',mine.aux(D5,w3.tail(200),m_,stw,mcol),'월색',mcol)

