exec(open('/tmp/dl/simC.py').read())
E_={}
for nm,(m,s) in MD.items(): E_[nm]=run(sig(m),s)['eq']
i,b=np.searchsorted(D,20170417),T;pickle.dump((D[i:b],E_),open('/tmp/dl/eqs.pkl','wb'));print({k:(len(v),round(float(v[-1]),2)) for k,v in E_.items()})
