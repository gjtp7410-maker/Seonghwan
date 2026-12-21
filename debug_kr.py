import requests, json
UA={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
j=requests.get("https://m.stock.naver.com/api/stocks/marketValue/KOSPI?page=1&pageSize=100",headers=UA,timeout=20).json()
print("TOP KEYS",list(j.keys()), "total:", j.get("totalCount"))
s=j["stocks"][0]; print("STOCK", json.dumps(s,ensure_ascii=False)[:1500])
print("n=",len(j["stocks"]))
i=requests.get("https://m.stock.naver.com/api/stock/005930/integration",headers=UA,timeout=20).json()
print("INTEG KEYS",list(i.keys()))
for t in i.get("totalInfos",[]): print("  ",t.get("code"),t.get("key"),t.get("value"))
print("INDUSTRY", i.get("industryCode"), json.dumps(i.get("industryCompareInfo",[])[:1],ensure_ascii=False)[:300])
