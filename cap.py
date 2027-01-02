import requests,pandas as pd,time,json
S=requests.Session();S.headers["User-Agent"]="Mozilla/5.0";o=[]
for t in "360750.KS 133690.KS 132030.KS 411060.KS 305080.KS 308620.KS 304660.KS 069500.KS 229200.KS 114800.KS 251340.KS 153130.KS 130730.KS 261240.KS 381180.KS 148070.KS 114260.KS ^KS11 ^KQ11 ^GSPC ^NDX KRW=X GC=F SPY QQQ TLT IEF GLD SHY SMH".split():
    for a in range(4):
        try:
            r=S.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",params=dict(period1=1104537600,period2=int(time.time()),interval="1d",events="div,split"),timeout=30);j=r.json()["chart"]["result"][0];q=j["indicators"]["quote"][0];d=pd.DataFrame(dict(t=j["timestamp"],open=q["open"],high=q["high"],low=q["low"],close=q["close"],adj=j["indicators"].get("adjclose",[{"adjclose":q["close"]}])[0]["adjclose"]))
            d["d"]=(pd.to_datetime(d.t,unit="s",utc=True).dt.tz_convert(j["meta"]["exchangeTimezoneName"])).dt.strftime("%Y%m%d");d["s"]=t;o.append(d.drop(columns="t"));print(t,len(d),d.d.iloc[0]);break
        except Exception as e: print(t,a,repr(e)[:100]);time.sleep(5)
pd.concat(o).to_csv("cap_as.csv.gz",index=False)
