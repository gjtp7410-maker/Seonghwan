import numpy as np,time,json
from concurrent.futures import ThreadPoolExecutor
from collector import fchart
import themes
_,L=themes.etf_list();print(len(L),list(L.values())[0]);json.dump(L,open('etflist.json','w'),ensure_ascii=False)
def f(c):
    for i in range(3):
        try: x=fchart(c,'day',1300);return c,x[['date','open','high','low','close','volume']].to_numpy(np.float64)
        except Exception as e: time.sleep(2)
    print('실패',c);return c,None
with ThreadPoolExecutor(12) as p: R=[r for r in p.map(f,L) if r[1] is not None and len(r[1])]
print(len(R),sum(len(r[1]) for r in R));np.savez_compressed('vol.npz',k=np.repeat([r[0] for r in R],[len(r[1]) for r in R]),v=np.vstack([r[1] for r in R]).astype(np.float64))
