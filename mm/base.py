"""TOP 5·보조의 날마다 계좌값과 쉬는 돈 비율"""
import os,sys;sys.path.insert(0,'/tmp/dl');os.chdir('/tmp/dl');s=open('/tmp/dl/simC.py').read().replace("/tmp/st/js.so","/tmp/mm/jc.so").replace("eq=np.ones(T)","eq=np.ones(2*T)").replace("eq=eq[i:b]","eq=eq[i:b],cash=eq[T+i:T+b]");exec(s)
o={}
for nm,(m,s_) in MD.items(): r=run(sig(m),s_);o[nm]=dict(eq=r['eq'],cash=r['cash'],c=r['c'],m=r['m'],tr=r['tr']);print(nm,round(r['c'],1),round(r['m'],1),'쉬는 돈 평균',round(r['cash'].mean()*100),'%')
pickle.dump(dict(d=D[np.searchsorted(D,20170417):],o=o,CS=CS),open('/tmp/mm/base.pkl','wb'))
