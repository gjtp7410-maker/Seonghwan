import requests, re, json
UA={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
def show(name,url,**kw):
    try:
        r=requests.get(url,headers=UA,timeout=20,**kw)
        print(f"== {name} status={r.status_code} len={len(r.content)} ctype={r.headers.get('content-type')}")
        t=r.text
        print("code= count:",t.count("code="),"| tltle:",t.count("tltle"))
        print(t[:600].replace("\n"," "))
    except Exception as e: print(f"== {name} ERR {e}")
show("naver_sise","https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page=1")
show("naver_m_api","https://m.stock.naver.com/api/stocks/marketValue/KOSPI?page=1&pageSize=5")
show("naver_m_api2","https://m.stock.naver.com/api/stocks/marketValue/KOSDAQ?page=1&pageSize=5")
show("naver_integration","https://m.stock.naver.com/api/stock/005930/integration")
show("krx_ticker_json","http://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd",params={})
