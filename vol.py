import json,re,time
from concurrent.futures import ThreadPoolExecutor
from collector import get
import collector
codes=json.load(open('codes.json'))
def f(k):
    for i in range(3):
        try:
            r=get(f"https://navercomp.wisereport.co.kr/v2/company/c1020001.aspx?cmp_cd={k}",retries=1,timeout=20);r.encoding='utf-8';return k,r.text
        except Exception as e: er=repr(e)[:120];time.sleep(1+i)
    return k,'ERR '+er
with ThreadPoolExecutor(6) as p: R=dict(p.map(f,codes))
bad=[k for k,v in R.items() if v.startswith('ERR')];print(len(R),'실패',len(bad),[R[k] for k in bad[:3]])
S={k:R[k] for k in ('010950','005930','111710') if k in R}
def tb(h):
    out=[]
    for t in re.findall(r'<table.*?</table>',h,re.S):
        if '구성비' in t or '매출' in t:
            rows=[[re.sub(r'<[^>]+>|&nbsp;|\s+',' ',c).strip() for c in re.findall(r'<t[hd].*?</t[hd]>',tr,re.S)] for tr in re.findall(r'<tr.*?</tr>',t,re.S)];out.append(rows)
    return out
json.dump({'t':{k:tb(v) for k,v in R.items()},'s':S,'bad':bad},open('hold.json','w'),ensure_ascii=False);open('vol.npz','w').write('')
