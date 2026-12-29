import json,re,time
from concurrent.futures import ThreadPoolExecutor
import themes
from collector import get
_,L=themes.etf_list();K=[k for k,v in L.items() if v['etfTabCode'] in (1,2,3) and not re.search('인버스|레버리지|2X',v['itemname'])]
def f(k):
    out=[];er=None
    for s in range(0,2000,100):
        for i in range(3):
            try: j=get(f"https://stock.naver.com/api/domestic/detail/{k}/ETFComponent",retries=2,timeout=15,params={"startIdx":s,"pageSize":100}).json();break
            except Exception as e: j=None;er=repr(e)[:100];time.sleep(1)
        if not j: break
        n=[[x.get("componentItemCode"),float(x["weight"]) if x.get("weight") else None] for x in j]
        if out and n and n[0]==out[0]: break
        out+=n
        if len(j)<100: break
    return k,out,er
with ThreadPoolExecutor(8) as p: R=list(p.map(f,K))
print(len(K),sum(1 for r in R if r[1]),[r for r in R if not r[1]][:3]);json.dump({k:o for k,o,_ in R},open('hold.json','w'));open('vol.npz','w').write('')
