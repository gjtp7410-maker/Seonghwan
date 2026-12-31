"""web/index.html → web/share.html: 다른 사람에게 보여 줄 읽기용 화면.
주인의 보유 기록·계정 저장·새로고침·AI를 빼고, 사라는 말로 읽히는 문장을 조건 설명으로 바꾼다.
즐겨찾기는 보는 사람의 기기에만 남는다."""
import re
from pathlib import Path

s = Path("web/index.html").read_text(encoding="utf-8")


def r(a, b, n=1):
    global s
    c = s.count(a)
    assert c == n if n else c, (c, a[:90])
    s = s.replace(a, b)


def cut(a, b, new=""):
    """a부터 b 앞까지 바꾼다"""
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    i = s.index(a)
    s = s[:i] + new + s[s.index(b, i):]


# 1) 주인 계정에 닿는 기능
MO = s[s.index("function marketOpen(m) {"):s.index("async function refresh(auto)")].rstrip()
cut("// ---------- 시세 새로고침 (예약", "// ---------- 시작 ----------", "const refMsg = () => {}, push = () => {}, pushDoc = () => {};\n" + MO + "\n\n")
cut("  try { sample = await window.claude?.use?.('sample');", "  drawTop(); drawHome();\n  setMode();")
cut("  window.claude?.use?.('db')", "}\nconst hot = window.claude?.hot;")
r("scr_v1", "scr_share_v2", 0)
s = re.sub(r'<button type="button" class="icb" id="refBtn".*?</button>', "", s, count=1)
r(" 위의 ‘새로고침’을 누르면 2~3분 안에 나와요.", "")
cut("화면을 열거나 새로고침하면 시세를 새로 받아요.", "<br><button id=\"copy\">", "시세와 신호는 하루 두 번쯤 자동으로 바뀌어요. 위에 적힌 시각의 숫자라 지금 시세와 다를 수 있어요. 공개된 자료를 정해진 규칙으로 계산한 참고 화면이고, 특정 종목을 권하는 것이 아니에요. 투자 판단과 책임은 본인에게 있어요.")

# 2) 보유 기록
r("const LISTS = {all: '전체', hold: '보유', fav: '즐겨찾기', buy: '사는 신호', my: '내 조건'};", "const LISTS = {all: '전체', fav: '즐겨찾기', buy: '조건 충족', my: '추세 조건'};")
cut('    <div class="cta">${own ?', '<div id="fmw"></div></div>`;', "    ")
r("hold: S.hold, fav: S.fav, synced", "fav: S.fav, synced")
r("S.hold = {kr: {}, us: {}, crypto: {}, ...(S.hold || {})};", "S.hold = {kr: {}, us: {}, crypto: {}};")
cut("${!own && !mod && p ? fold('f2', '지금 산다면 언제 팔까요'", "${fold('f3',")
cut("${fold('f8', '예전에 쓰던 매매 규칙'", "${fold('f9',")
r(" 휴대폰 알림과 위젯은 TOP 5만 알려줘요.", "")

# 3) 사라는 말로 읽히는 문장
r("`살 종목이 ${buy.length}개 있어요`", "`조건을 채운 종목이 ${buy.length}개 있어요`")
r("'오늘은 살 종목이 없어요'", "'오늘은 조건을 채운 종목이 없어요'")
r("'모델 조건을 모두 채웠어요. 다음 거래일 시가에 사는 자리예요.'", "'모델 조건을 모두 채운 종목이에요. 사라는 뜻은 아니에요.'")
r("'시장이 약해서 새로 사는 걸 쉬는 때예요.'", "'시장이 약해서 모델이 쉬는 때예요.'")
r("'조건을 다 채운 종목이 없어요. 기다리면 돼요.'", "'조건을 다 채우면 여기에 나와요.'")
r(" · 전체 돈의 20%</small></span><span class=\"go1\">", "</small></span><span class=\"go1\">")
r("${F.next}에 전체 돈의 20%만큼 사는 자리예요.", "정해 둔 조건을 모두 채웠다는 뜻이고, 사라는 뜻은 아니에요.")
r("새로 사는 자리는 아니에요.", "실제 돈이 아니라 모델이 산 것으로 적은 기록이에요.")
r("'지금은 사지 않아요'", "'조건이 모자라요'")
r("40%보다 낮으면 새로 사지 않아요.", "40%보다 낮으면 모델이 쉬어요.")
r("사는 신호가 아니라 흐름이에요.", "추천이 아니라 흐름이에요.")
r("사는 신호가 떴어요", "조건을 모두 채웠어요")
r("지금 사는 신호가 ${L.length}개 있어요", "조건을 채운 종목이 ${L.length}개 있어요")
r("지금은 사는 신호가 없어요", "지금은 조건을 채운 종목이 없어요")
r("사는 신호", "조건 충족", 0)
r("사도 되는 때", "조건이 맞는 때", 0)
r("'사도 돼요'", "'조건 맞음'")
r("싸게 살 자리", "많이 내린 정도")

r(" 새로 사기보다 보유 종목의 매도 기준을 먼저 챙기세요.", "")

# 4) 이름과 안내
r("<title>내 투자 스크리너</title>", "<title>투자 조건 스크리너</title>")
r('<h1 id="ttl">내 투자</h1>', '<h1 id="ttl">투자 조건 스크리너</h1>')
r("S.hm ? '내 투자' :", "S.hm ? '투자 조건 스크리너' :")
s = re.sub(r'<meta name="claude:search" content="[^"]*">', '<meta name="claude:search" content="국내주식, 미국주식, 코인을 정해진 조건으로 거르는 읽기용 스크리너. 홈에서 시장 상황과 조건을 채운 종목을 보고, 종목을 누르면 차트, 모자란 조건, 60일 확률, 점수와 계산 근거가 나온다. 테마 탭에는 업종 흐름과 세계 테마 순위가 있다. 시세는 하루 두 번쯤 바뀌며 투자 권유가 아닌 참고 화면이다.">', s, count=1)
r('<div class="r2" id="upd">불러오는 중…</div>', '<div class="r2" id="upd">불러오는 중…</div>\n    <style>#shn{margin:-2px 0 12px;font-size:13px;line-height:1.5;color:var(--mute);display:block!important}.say,#shn{word-break:keep-all}</style><div id="shn">조건을 계산해 보여 주는 참고 화면이에요. 투자 권유가 아니고, 시세는 실제와 다를 수 있어요.</div>')

s = s.replace("내 투자", "기록")

for w in ("trig_", "callTool", "use?.(", "fire_trigger", "사는 신호", "refBtn", "내 투자"):
    assert w not in s, w
Path("web/share.html").write_text(s, encoding="utf-8")
i = s.index('<script type="module">') + 22
Path("/tmp/share.mjs").write_text(s[i:s.index("</script>", i)], encoding="utf-8")
print("share.html", len(s.encode()))
