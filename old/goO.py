import sys;sys.path[:0]=['/tmp/old','/home/claude/seonghwan','/tmp/all']
from sigO import *
Q=json.load(open('/tmp/old/qd.json'))
if __name__=='__main__':
    import time;t0=time.time();R={}
    with Pool(2) as p:
        for n,(c,o) in enumerate(p.imap_unordered(run,[(c,bool(q)) for c,q in Q.items()])):
            R[c]=o
            if n%50==0: print(n,len(Q),round(time.time()-t0),flush=True)
    pickle.dump(R,open('/tmp/old/RO.pkl','wb'));print('끝',round(time.time()-t0),sum(x[2] for o in R.values() for x in o))
