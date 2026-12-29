import json,re,time
from collector import get
o={}
def t(n,f):
    try: o[n]=f();print(n,len(o[n]) if hasattr(o[n],'__len__') else o[n],str(o[n])[:200])
    except Exception as e: o[n]='ERR '+repr(e)[:200];print(n,o[n])
def ent(ty,base):
    S=[]
    for p in range(1,25):
        r=get(f"https://finance.naver.com/sise/{base}?type={ty}&page={p}",retries=2,timeout=15);r.encoding='euc-kr';c=re.findall(r'code=(\w{6})',r.text);c=list(dict.fromkeys(c))
        if not c or set(c)<=set(S): break
        S+=[x for x in c if x not in S]
    return S
for ty in('KPI200','KSQ150','KOSDAQ150','KQ150'): t('ent_'+ty,lambda:ent(ty,'entryJongmok.naver'))
for k in('229200','069500'):
    def w():
        r=get(f"https://navercomp.wisereport.co.kr/v2/ETF/index.aspx?cmp_cd={k}",retries=2,timeout=20);r.encoding='utf-8';m=re.search(r'CU_data\s*=\s*(\{.*?\});',r.text,re.S);return json.loads(m.group(1))['grid_data'] if m else 'no '+r.text[:300]
    t('wise_'+k,w)
    for q in({"startIdx":100,"pageSize":100},{"startIdx":1,"pageSize":100},{"page":2,"pageSize":100},{"startIdx":0,"pageSize":200}):
        t(f'comp_{k}_{q}',lambda:[x.get('componentItemCode') for x in get(f"https://stock.naver.com/api/domestic/detail/{k}/ETFComponent",retries=1,timeout=15,params=q).json()])
for ty in('KPI200','KOSDAQ150','KSQ150','KOSDAQ'):
    t('m_'+ty,lambda:[x['itemCode'] for p in range(1,5) for x in get(f"https://m.stock.naver.com/api/index/{ty}/enrollStocks",retries=1,timeout=15,params={"page":p,"pageSize":60}).json().get('stocks',[])])
json.dump(o,open('hold.json','w'),ensure_ascii=False);open('vol.npz','w').write('')
