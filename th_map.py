import json,re,time
from concurrent.futures import ThreadPoolExecutor
from collector import get
def J(u,**p): return get(u,retries=3,timeout=12,params=p).json()
T=[];p=1
while True:
    j=J("https://m.stock.naver.com/api/stocks/theme",page=p,pageSize=100);g=j.get("groups") or [];T+=g
    if p==1: print("KEYS",list(j),json.dumps(g[:2],ensure_ascii=False)[:900],flush=True)
    if len(g)<100 or p>10: break
    p+=1
print("THEMES",len(T),len({t["no"] for t in T}),flush=True)
def f(t):
    L=[];p=1
    try:
        while True:
            j=J(f"https://m.stock.naver.com/api/stocks/theme/{t['no']}",page=p,pageSize=100);s=j.get("stocks") or []
            L+=[x["itemCode"] for x in s]
            if len(s)<100 or p>5: break
            p+=1
    except Exception as e: print("실패",t["no"],repr(e)[:150],flush=True)
    return {"no":t["no"],"n":t["name"],"m":L}
with ThreadPoolExecutor(6) as ex: R=list(ex.map(f,T))
R=[r for r in R if r["m"]];json.dump(R,open("themes_map.json","w"),ensure_ascii=False);A={c for r in R for c in r["m"]}
print("MAP",len(R),"종목",len(A),"안랩",[r["n"] for r in R if "053800" in r["m"]],[(r["n"],len(r["m"])) for r in R[:15]])
