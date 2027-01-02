from eng import *
S={};mid=lambda n:(roll(H,n,'max')+roll(L,n,'min'))/2
TK,KJ=mid(9),mid(26);SA=lag((TK+KJ)/2,26);SB=lag(mid(52),26);top=np.fmax(SA,SB);bot=np.fmin(SA,SB);UPM=UP[:,None]
h20=lag(roll(H,20,'max'))
s=OKU&(C>top)&(C>h20)&~(lag(C)>lag(h20))&(SA>SB)
S['일목 구름+돌파']=make(s,stop=lambda t,j,p:top[t,j] if top[t,j]<p else p*.95,ex=C<bot)
S['일목 구름+돌파(장 좋을때)']=make(s&UPM,stop=lambda t,j,p:top[t,j] if top[t,j]<p else p*.95,ex=C<bot)
S['일목 구름 막 넘음']=make(OKU&(C>top)&~(lag(C)>lag(top)),ex=C<bot)
# 슈퍼트렌드·하이킨아시(흔한 형태)
HC=(O+H+L+C)/4;HO=np.full(C.shape,np.nan)
for j in np.flatnonzero(OKU.any(0)):
    p=np.nan
    for t in np.flatnonzero(~np.isnan(C[:,j])):
        HO[t,j]=(O[t,j]+C[t,j])/2 if np.isnan(p) else p
        p=(HO[t,j]+HC[t,j])/2
M50=roll(C,50,'mean');up=HC>HO;nol=(np.minimum(HO,HC)<=L*1.002)
s=OKU&up&nol&(lag(up.astype(float))==0)&(C>M50)
S['하이킨아시(50일선 위)']=make(s,ex=HC<HO)
pickle.dump(S,open('m6.pkl','wb'))
for n,X in S.items(): line(n,X,risk=.01,cap=.2,slots=10)
