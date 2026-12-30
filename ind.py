import json,time,yfinance as yf
from yfinance import EquityQuery as Q
G={"9":{"AI·반도체":["Semiconductors","Semiconductor Equipment & Materials","Software - Application","Software - Infrastructure","Information Technology Services","Electronic Components","Computer Hardware"],
"전력·에너지":["Electrical Equipment & Parts","Solar","Uranium","Utilities - Regulated Electric","Utilities - Independent Power Producers","Utilities - Renewable","Utilities - Diversified"],
"미디어·콘텐츠":["Entertainment","Electronic Gaming & Multimedia","Internet Content & Information","Broadcasting"],
"바이오·의료":["Biotechnology","Medical Devices","Medical Instruments & Supplies","Diagnostics & Research","Health Information Services"],
"디지털 금융":["Financial Data & Stock Exchanges","Credit Services"],"우주·항공·방산":["Aerospace & Defense"],"뷰티·패션":["Household & Personal Products","Apparel Manufacturing","Footwear & Accessories","Luxury Goods"],"교육·지식":["Education & Training Services"]},
"1":{"유통":["Discount Stores","Department Stores","Grocery Stores","Internet Retail","Specialty Retail","Apparel Retail","Home Improvement Retail","Food Distribution","Medical Distribution","Industrial Distribution","Electronics & Computer Distribution","Rental & Leasing Services"],
"해운·조선":["Marine Shipping"],"물류·수산·물":["Integrated Freight & Logistics","Trucking","Utilities - Regulated Water","Beverages - Brewers","Beverages - Wineries & Distilleries","Beverages - Non-Alcoholic"]}}
o={};bad=[]
for no,g in G.items():
    for n,L in g.items():
        for i in L:
            c=0;off=0;i=i.replace(" - ","—")
            while True:
                r=None
                for a in range(3):
                    try: r=yf.screen(Q("and",[Q("eq",["region","us"]),Q("is-in",["exchange","NMS","NGM","NCM","NYQ","ASE"]),Q("eq",["industry",i]),Q("gte",["intradaymarketcap",300000000])]),offset=off,size=250,sortField="intradaymarketcap",sortAsc=False);break
                    except Exception as e: er=repr(e)[:200];time.sleep(4)
                if not r or not r.get("quotes"): break
                for x in r["quotes"]: o.setdefault(x["symbol"].replace(".","-"),[]).append(f"{no}:{n}");c+=1
                off+=250
                if off>=r.get("total",0): break
            print(i,c,"" if c else er if r is None else "0");time.sleep(.3)
            if not c: bad.append(i)
print("없음",bad,len(o));json.dump(o,open("ind.json","w"),ensure_ascii=False)
