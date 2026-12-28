"""종목별 5일·20일 등락, 거래대금 5일/60일을 주말과 최근 날짜마다 저장"""
import sys,numpy as np,pandas as pd,lab
from collector import fchart
m,a,b=sys.argv[1].split("-");a,b=int(a),int(b);tb=lab.B.load_table;full=tb("kr");lab.B.load_table=lambda k:full.iloc[a::b]
H=lab.load("kr");x=fchart("KOSPI","day",2700);di=pd.to_datetime(x["date"].astype(int).astype(str));di=pd.DatetimeIndex(di);p=di.to_period("W-SUN");cal=di[np.r_[p[1:]!=p[:-1],False]|(di>="2026-08-31")]
O=[]
for k,d in H.items():
    c=d["close"];v=(c*d["volume"]);q=pd.DataFrame(dict(r1=c.pct_change(),r5=c.pct_change(5),r20=c.pct_change(20),v5=v.rolling(5).mean(),v60=v.rolling(60).mean(),hi=c/d["high"].rolling(252,min_periods=100).max()-1));q=q.reindex(cal).dropna(subset=["r20"]).astype("float32");q["k"]=k;O.append(q.rename_axis("dt").reset_index())
pd.concat(O).to_pickle("panel.pkl");print("PANEL",len(O))
