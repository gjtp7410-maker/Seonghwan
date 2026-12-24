import requests,json,re,time
H={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36"}
def p(n,u,m="get",k=700,enc=None,**kw):
    try:
        t=time.time();r=getattr(requests,m)(u,headers={**H,**kw.pop("h",{})},timeout=20,**kw)
        if enc: r.encoding=enc
        print("\n####",n,r.status_code,len(r.content),round(time.time()-t,1));x=re.sub(r"\s+"," ",re.sub(r"<script.*?</script>|<style.*?</style>","",r.text,flags=re.S));print(x[:k]);return r
    except Exception as e: print("\n####",n,"X",repr(e)[:200])
for n in("management","trading_halt","investment_alert"):
    r=p(n,f"https://finance.naver.com/sise/{n}.naver",k=0,enc="euc-kr")
    if r is not None: a=re.findall(r"code=(\d{6})[^>]*>([^<]+)<",r.text);print(len(a),a[:6]);i=r.text.find(a[0][0]) if a else 0;print(re.sub(r"\s+"," ",r.text[i:i+900]))
for c in("053800","005930","011000"):
    r=p("basic"+c,f"https://m.stock.naver.com/api/stock/{c}/basic",k=1500 if c=="011000" else 200)
    r=p("annual"+c,f"https://m.stock.naver.com/api/stock/{c}/finance/annual",k=0)
    try:
        j=r.json()["financeInfo"];print([x["key"] for x in j["trTitleList"]]);[print(x["title"],[v["value"] for v in x["columns"].values()]) for x in j["rowList"]]
    except Exception as e: print(repr(e)[:200])
K={"Referer":"https://kind.krx.co.kr/","X-Requested-With":"XMLHttpRequest"}
p("kind관리","https://kind.krx.co.kr/investwarn/adminissue.do","post",k=1500,h=K,data={"method":"searchAdminIssueSub","currentPageSize":"3000","pageIndex":"1","orderMode":"1","orderStat":"D","searchMode":"","searchCodeType":"","searchCorpName":"","repIsuSrtCd":"","forward":"adminissue_sub","paxreq":"","outsvcno":"","marketType":""})
p("kind환기","https://kind.krx.co.kr/investwarn/investattentwarnrisky.do?method=investattentwarnriskyMain",k=300,h=K)
p("kind환기2","https://kind.krx.co.kr/investwarn/hwangiissue.do?method=searchHwangiIssueMain",k=300,h=K)
p("kind불성실","https://kind.krx.co.kr/investwarn/undisclosure.do","post",k=1500,h=K,data={"method":"searchUnfaithfulDisclosureCorpSub","currentPageSize":"3000","pageIndex":"1","orderMode":"1","orderStat":"D","forward":"undisclosure_sub","marketType":"","fromDate":"2025-12-24","toDate":"2026-12-24"})
r=p("kind메뉴","https://kind.krx.co.kr/main.do?method=loadInitPage&scrnmode=1",k=0,h=K)
if r is not None: print(sorted(set(re.findall(r"/investwarn/[\w.?=&;]+|/corpgeneral/[\w.?=&;]+",r.text)))[:40])
r=p("nasdaqtraded","https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt",k=300)
if r is not None:
    L=[x.split("|") for x in r.text.splitlines()];h=L[0];i=h.index("Financial Status");import collections;print(collections.Counter(x[i] for x in L[1:] if len(x)==len(h)))
r=p("upbit","https://api.upbit.com/v1/market/all?is_details=true",k=300)
r=p("binance","https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products?includeEtf=true",k=300)
try: print([x["b"] for x in r.json()["data"] if "Monitoring" in (x.get("tags") or []) and x["q"]=="USDT"])
except Exception as e: print(repr(e)[:100])
