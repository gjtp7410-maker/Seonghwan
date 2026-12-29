import requests,re,time
H={'User-Agent':'Mozilla/5.0'}
r=requests.get('https://finance.naver.com/research/company_list.naver',headers=H,timeout=20);t=r.content.decode('euc-kr','ignore');print(r.status_code,re.findall(r'<option value="(\d+)"[^>]*>([^<]+)',t))
for c in('003490','086790','093320','089860','068270','012630','053800'):
    B={}
    for p in range(1,6):
        t=requests.get(f'https://finance.naver.com/research/company_list.naver?searchType=itemCode&itemCode={c}&page={p}',headers=H,timeout=20).content.decode('euc-kr','ignore')
        for m in re.finditer(r'company_read\.naver\?nid=(\d+)[^"]*"[^>]*>([^<]+)</a></td>\s*<td>([^<]+)</td>.*?class="date"[^>]*>([\d.]+)',t,re.S): B[m[1]]=(m[3],m[4],m[2])
        time.sleep(.3)
    print(c,len(B),[v for v in B.values() if '한국투자' in v[0]][:6],sorted({v[0] for v in B.values()}))
