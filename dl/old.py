import io,contextlib,sys,pickle
with contextlib.redirect_stdout(io.StringIO()): exec(open('/tmp/st/seed9.py').read())
print([ (k_,type(v).__name__,getattr(v,'shape',None)) for k_,v in globals().items() if isinstance(v,np.ndarray) and v.ndim>=1 and v.shape[-1]==len(cj)][:60])
import inspect
try: print(inspect.getsource(pack))
except Exception as e: print('pack',e)
print(MD,len(LIT),LIT.shape)
dy=np.array([int(x.replace('-','')) for x in D_])
S_={}
for n in MD:
    c,s=MD[n];S_[n]=dict(chart=LIT[list(c)].all(0),all=allm,th=cnt7,lk=LKN2)
pickle.dump(dict(code=np.array(K)[cj].astype(str),day=dy[ct],rs=rsc,S=S_,m={n:sel(n)[0] for n in MD},r1=g_('r1'),g=g_('g120',999.)),open('/tmp/dl/old.pkl','wb'));print('ok',dy[0],dy[tS],dy[-1],len(K))
print([ (k_,getattr(v,'shape',None)) for k_,v in G.items()][:60])
pickle.dump(dict(dy=dy,K=np.array(K).astype(str),G={k_:np.asarray(v) for k_,v in G.items() if k_ in('rs','br','cap','mc','atr','tie','g120','r1','adr','bx','ow','kos')}),open('/tmp/dl/G.pkl','wb'))
