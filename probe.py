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
ds=[D.date(2026,12,28),D.date(2026,12,1),D.date(2026,11,2),D.date(2026,10,1),D.date(2026,9,1),D.date(2026,8,3),D.date(2026,7,1),D.date(2026,6,26)]
for n,f in (("K200","2ETF01"),("Q150","2ETF54")):
    bad=0
    for d in ds:
        y=d.strftime("%Y%m%d");r=S.get(f"https://www.samsungfund.com/api/v1/kodex/product-pdf/{f}.do?gijunYMD={y}",timeout=20)
        try: L=r.json()["pdf"]["list"];c=[(str(x["itmNo"]),x["secNm"]) for x in L if x.get("itmNo")]
        except Exception: print("ERR",n,y,r.status_code,r.headers.get("content-type"),re.sub(r"\\s+"," ",r.text)[:200],flush=True);bad+=1;c=None
        if c and len(c)>100: R.setdefault(n,{})[y]=c
        print(n,y,c and len(c),c and c[1:4],flush=True);time.sleep(3)
        if bad>=2: break
json.dump(R,open("members.json","w"),ensure_ascii=False)
