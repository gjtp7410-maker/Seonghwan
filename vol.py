import numpy as np,time,json
from concurrent.futures import ThreadPoolExecutor
from collector import fchart
K=open('codes.txt').read().split()+['KOSPI','KOSDAQ']
def f(c):
    for i in range(3):
        try: x=fchart(c,'day',2560);return c,x[['date','open','high','low','close','volume']].to_numpy(np.float64)
        except Exception as e: er=e;time.sleep(2)
    print('실패',c,repr(er)[:80]);return c,None
with ThreadPoolExecutor(10) as p: R=[r for r in p.map(f,K) if r[1] is not None]
print(len(R),sum(len(r[1]) for r in R),[(r[0],len(r[1])) for r in R[-2:]]);np.savez_compressed('vol.npz',k=np.repeat([r[0] for r in R],[len(r[1]) for r in R]),v=np.vstack([r[1] for r in R]).astype(np.float32),d=np.concatenate([r[1][:,0] for r in R]).astype(np.int32));json.dump([len(R)],open('hold.json','w'))
