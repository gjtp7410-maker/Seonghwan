import requests,re,json,time,datetime as D
S=requests.Session();S.headers.update({"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36","Referer":"https://www.samsungfund.com/etf/product/view.do"})
def pdf(f,d):
    for q in range(8):
        y=(d-D.timedelta(days=q)).strftime("%Y%m%d")
        try: L=S.get(f"https://www.samsungfund.com/api/v1/kodex/product-pdf/{f}.do?gijunYMD={y}",timeout=20).json()["pdf"]["list"]
        except Exception as e: print("ERR",f,y,repr(e)[:80]);time.sleep(1);continue
        time.sleep(.4)
        c=[(str(x["itmNo"]),x["secNm"]) for x in L if x.get("itmNo")]
        if len(c)>100: return y,c
    return None
R={}
ds=[D.date(2026,m,x) for m in range(6,13) for x in(1,15)]+[D.date(2026,6,26),D.date(2026,12,28)]+[D.date(y,m,28) for y in range(2017,2027) for m in(1,3,6,9,12) if (y,m)<(2026,6)]
for n,f in(("K200","2ETF01"),("Q150","2ETF54")):
    for d in sorted(set(ds)):
        r=pdf(f,d)
        if r: R.setdefault(n,{})[r[0]]=[c for c,_ in r[1]]
        if d>=D.date(2026,12,1) or d.year==2017: print(n,d,r and (r[0],len(r[1]),r[1][:4]),flush=True)
    print(n,"날짜 수",len(R.get(n,{})),{k:len(v) for k,v in list(R.get(n,{}).items())[::6]})
json.dump(R,open("members.json","w"))
