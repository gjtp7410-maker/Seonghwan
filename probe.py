import requests,re,json
S=requests.Session();S.headers.update({"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36","Referer":"https://finance.naver.com/"})
R={}
def t(n,f):
    try: r=f();print(n,"=>",len(r) if hasattr(r,'__len__') else r,str(r)[:300],flush=True);return r
    except Exception as e: print(n,"ERR",repr(e)[:200],flush=True)
def naver(code):
    o=[]
    for p in range(1,30):
        x=re.findall(r'code=(\d{6})',S.get(f"https://finance.naver.com/sise/entryJongmok.naver?&code={code}&page={p}",timeout=15).text);x=[c for c in dict.fromkeys(x) if c not in o]
        if not x: break
        o+=x
    return o
R['KPI200']=t('naver KPI200',lambda:naver('KPI200'))
for c in('KQ150','KSQ150','KOSDAQ150'): t('naver '+c,lambda:naver(c))
for c in('KPI200','KQ150','KSQ150','KOSDAQ150'):
    for u in(f"https://m.stock.naver.com/api/index/{c}/enrollStocks?page=1&pageSize=60",f"https://m.stock.naver.com/api/index/{c}/basic"): t(u,lambda:S.get(u,timeout=15).text)
def krx(ind,idx,d='20261228'):
    r=S.post("http://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd",data=dict(bld="dbms/MDC/STAT/standard/MDCSTAT00601",indIdx=ind,indIdx2=idx,trdDd=d,money=3,csvxls_isNo="false"),headers={"Referer":"http://data.krx.co.kr/contents/MDC/MDI/mdiLoader/index.cmd?menuId=MDC0201010106"},timeout=20);print(r.status_code,r.text[:200]);return [x["ISU_SRT_CD"] for x in r.json()["output"]]
R['krx200']=t('krx 200',lambda:krx('1','028'));R['krx150']=t('krx 150',lambda:krx('2','203'))
for c in('229200','232080','069500'):
    t('kodex/navercomp '+c,lambda:S.get(f"https://m.stock.naver.com/api/stock/{c}/etfAnalysis",timeout=15).text[:1500])
    t('wise '+c,lambda:(lambda h:(len(h),re.findall(r'CU_data\s*=\s*(\{.{0,600})',h)[:1]))(S.get(f"https://navercomp.wisereport.co.kr/v2/ETF/index.aspx?cmp_cd={c}",timeout=20).text))
t('kodex pdf',lambda:S.get("https://www.samsungfund.com/api/v1/kodex/product-pdf/2ETF54.do?gijunYMD=20261228",timeout=20).text[:600])
json.dump(R,open("out.json","w"))
