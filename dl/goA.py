from sigA import *
Z=np.load('/tmp/cl/m.npz');Q=dict(zip(Z['K'],Z['Q']));U=[c for c in np.unique(k) if c in Q]
if __name__=='__main__':
    import time;t0=time.time();R={}
    with Pool(2) as p:
        for n,(c,o) in enumerate(p.imap_unordered(run,[(c,Q[c][:6]=='KOSDAQ') for c in U])):
            R[c]=o
            if n%50==0: print(n,len(U),round(time.time()-t0),flush=True)
    pickle.dump(R,open('RA.pkl','wb'));print('끝',round(time.time()-t0))
