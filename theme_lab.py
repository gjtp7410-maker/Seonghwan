import json,requests,re
from collector import UA,get
r=requests.get("https://finance.naver.com/api/sise/etfItemList.nhn",headers=UA,timeout=20)
r.encoding="euc-kr"
L=json.loads(r.text)["result"]["etfItemList"]
print(len(L),L[0])
import collections
print(collections.Counter(x["etfTabCode"] for x in L))
for t in (2,1,3,7):
    print("### tab",t)
    for x in sorted([x for x in L if x["etfTabCode"]==t],key=lambda x:-x["marketSum"]):
        if t==2 or x["marketSum"]>=300: print(x["itemcode"],x["itemname"],x["marketSum"],x["amonut"],x["changeRate"],x["threeMonthEarnRate"],sep="|")
for u in ("https://m.stock.naver.com/api/stock/091160/etfAnalysis","https://m.stock.naver.com/api/stock/091160/integration",
  "https://m.stock.naver.com/api/etf/091160/component","https://stock.naver.com/api/domestic/detail/091160/ETFComponent?startIdx=0&pageSize=20",
  "https://navercomp.wisereport.co.kr/v2/ETF/index.aspx?cmp_cd=091160","https://finance.naver.com/item/main.naver?code=091160"):
    try:
        q=requests.get(u,headers=UA,timeout=15);t=q.text
        print("@@",u,q.status_code,len(t));
        i=t.find("CU_data"); i=max(i,0) if i>=0 else max(t.find("구성종목"),0)
        print(t[i:i+2500])
    except Exception as e: print("@@",u,repr(e)[:200])
