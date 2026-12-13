"""초록은행 금융 길잡이 프로토타입 v2 만들기 (2026-11-07). 결과: 02.분석/초록은행 금융 길잡이 프로토타입 v2.html

참고본 '초록은행 금융 길잡이 프로토타입 (1).html' 의 화면·움직임은 그대로 두고 데이터만 지금 결과로 바꾼다.
- 하려는 일 = _메뉴/하려는일_연결표.csv 중 길잡이표시 True (앱에서 안 되는 일은 넣지 않음, 2026-11-07 사용자 결정)
- '하려는 일' 고르기(길잡이 탭 문장 만들기)의 동사 = 고객 첫 발화에서 뽑은 동작(_동작/action_share_by_subtopic.csv) 중 그 일에서 가장 많은 것
- 전체 메뉴 탭 = 실제 은행 전체 메뉴 (우리은행 인터넷뱅킹 크롤링 그대로 + 카드는 우리카드 개인 메뉴, 기업 구간은 뺌. 2026-11-07 사용자 요청)
  구간 칩 → 왼쪽 1단계 → 오른쪽 2단계 제목·3단계 줄. 메뉴를 누르면 '이 메뉴 화면'(몇 단계 깊이인지)을 보여 주고,
  하려는 일과 연결된 메뉴면 '금융 길잡이에서는 이 일로 바로 와요'와 고객 말을 함께 보여 준다. 상세 화면의 '이 메뉴로 바로 가기'도 이 화면으로 간다.
- 상세 화면에 '연결된 메뉴'(우리은행·우리카드 크롤링 경로 + 근거 등급)를 넣는다. 화면 표기는 은행 이름을 빼고 '고객광장 › …', '카드 › …' 처럼 줄인다
- 동사는 데이터 기본값이 그 일의 대표 행동과 어긋나는 23개를 손으로 고쳤다 (VERB_FIX). 동작 사전 정확도가 71%(2차 확인)라
  화면 라벨로 그대로 쓰기에는 부족하기 때문이다. 고친 목록은 실행 때 출력한다.
- 토픽이 없어 대화 수가 0인 소주제는 subtopic_draft_v21.md 의 '키워드 N건'(첫 두 발화 낱말 수)을 대략값으로 쓰고 화면에 그렇게 밝힌다.
  예시가 없으면 참고본(v1)의 예시를 쓴다.
- 처리 순서·자주 묻는 질문·서류는 참고본(v1 소주제 번호로 같은 것)에서 가져온다. v1 에 없던 일(70 공과금)은 비워 둔다
"""
import json
import os
import re

import pandas as pd

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
REF = os.path.join(ROOT, "초록은행 금융 길잡이 프로토타입 (1).html")
import sys  # noqa: E402
# 전체 메뉴 탭 버전: pc = 우리은행 인터넷뱅킹 크롤링 / app = 모바일 앱 화면 구도 그대로 / app6 = 앱 메뉴를 6개 대주제로 다시 묶음
MODE = sys.argv[1] if len(sys.argv) > 1 else "pc"
assert MODE in ("pc", "app", "app6"), MODE
OUT = os.path.join(ROOT, {"pc": "초록은행 금융 길잡이 프로토타입 v2.html", "app": "초록은행 금융 길잡이 프로토타입 v3 앱구도.html",
                          "app6": "초록은행 금융 길잡이 프로토타입 v3 6개섹션.html"}[MODE])
html = open(REF, encoding="utf-8").read()
OLD = {x["id"]: x for x in json.loads(re.search(r'<script id="gdata" type="application/json">(.*?)</script>', html, re.S).group(1))["subs"]}
OLD_EVENTS = json.loads(re.search(r'<script id="gdata" type="application/json">(.*?)</script>', html, re.S).group(1))["events"]

B = pd.read_csv(os.path.join(ROOT, "_메뉴", "하려는일_연결표.csv"), dtype=str).fillna("")
# 앱판: 우리은행 사이트로는 안 되던 일도 슈퍼SOL 에 맞는 메뉴가 있으면(보험·증권 탭) 넣는다 — '앱에서 되는 일만 넣는다'를 앱 기준으로 적용
APP_SHOW = set()
if MODE != "pc":
    from app_menu_1107 import APP_ONLY, app_link as _al  # noqa: E402
    _l = _al()
    APP_SHOW = {b for b in APP_ONLY if _l.get(b)}
B = B[(B["길잡이표시"] == "True") | B["B_ID"].isin(APP_SHOW)].reset_index(drop=True)
B["하려는일"] = [re.sub(r"\s*→\s*\S+ 연결$", "", n) if b in APP_SHOW else n for b, n in zip(B["B_ID"], B["하려는일"])]
V = pd.read_csv(os.path.join(ROOT, "_사건트리", "subtopic_v2.csv"), dtype=str).fillna("").set_index("번호")
M = pd.read_csv(os.path.join(ROOT, "_메뉴", "subtopic_menu_map.csv"), dtype=str).fillna("").set_index("번호")
E = pd.read_csv(os.path.join(ROOT, "_메뉴", "연결근거_등급.csv"), dtype=str).fillna("")
SH = pd.read_csv(os.path.join(ROOT, "_동작", "action_share_by_subtopic.csv"), dtype=str).fillna("")
SH["비율"] = SH["비율"].astype(float)
U = pd.read_csv(os.path.join(ROOT, "_동작", "action_units.csv"), dtype=str).fillna("")
ASK = "알아보기(질문)"

# 동작 → 길잡이 문장에 들어갈 말 ('[ ] 하고 싶어요')
VLABEL = {"잃어버림·막기": "분실 신고", "잘못 보낸 돈 돌려받기": "잘못 보낸 돈 돌려받기", "안 될 때(오류·잠김)": "오류 해결",
          "없애기(해지·해제·취소)": "해지·취소", "떼기·발급받기": "증명서·발급", "바꾸기(변경)": "정보 바꾸기",
          "늘리기·줄이기(한도·기간)": "한도·기간 조정", "만들기(가입·개설·신청)": "새로 가입·신청", "보내기(이체·송금)": "돈 보내기",
          "돈 찾기(출금)": "돈 찾기", "내기·갚기(납부·상환)": "내기·갚기", "받기(청구·보상)": "보험금·보상 받기",
          "보기(조회·확인)": "조회·확인", ASK: "알아보기"}
# 나눈 하려는 일은 나눈 근거의 동작을 쓴다
SPLIT_VERB = {"2a": "내기·갚기(납부·상환)", "2b": "바꾸기(변경)", "34a": "보내기(이체·송금)", "34b": "만들기(가입·개설·신청)",
              "48a": "만들기(가입·개설·신청)", "48b": "내기·갚기(납부·상환)", "62a": "떼기·발급받기", "62b": "바꾸기(변경)"}


# 데이터 기본값(가장 많은 동작)이 그 일의 대표 행동과 어긋나는 것 — 손으로 고침
VERB_FIX = {"71": "없애기(해지·해제·취소)", "72": "안 될 때(오류·잠김)", "4": "보기(조회·확인)", "15": "보기(조회·확인)", "18": "떼기·발급받기", "20": "떼기·발급받기", "26": "안 될 때(오류·잠김)",
            "28": "잘못 보낸 돈 돌려받기", "29": "잃어버림·막기", "32": "바꾸기(변경)", "33": "만들기(가입·개설·신청)", "39": "만들기(가입·개설·신청)",
            "40": "보기(조회·확인)", "42": "만들기(가입·개설·신청)", "43": "만들기(가입·개설·신청)", "44": "만들기(가입·개설·신청)",
            "46": "만들기(가입·개설·신청)", "50": "보기(조회·확인)", "52": "내기·갚기(납부·상환)", "56": "만들기(가입·개설·신청)",
            "57": "없애기(해지·해제·취소)", "58": "돈 찾기(출금)", "61": "떼기·발급받기", "63": "만들기(가입·개설·신청)", "64": "잃어버림·막기"}
KW = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"^\| (\d+) \|.*?키워드 (\d+)건", open(os.path.join(ROOT, "_사건트리", "subtopic_draft_v21.md"), encoding="utf-8").read(), re.M)}


def verb_of(no, bid):
    if bid in SPLIT_VERB:
        return SPLIT_VERB[bid]
    if bid in VERB_FIX:
        return VERB_FIX[bid]
    g = SH[(SH["번호"] == no) & (SH["동작"] != ASK)].sort_values("비율", ascending=False)
    return g.iloc[0]["동작"] if len(g) and g.iloc[0]["비율"] >= 0.2 else ASK


def show_path(p):
    p = re.sub(r"^우리카드 개인 > ", "카드 > ", p)
    p = re.sub(r"^고객광장\(상세\) > ", "고객광장 > ", p)
    p = re.sub(r"^개인 > ", "", p)
    return p.replace(" > ", " › ")


subs, bid2id = [], {}
for i, r in B.iterrows():
    sid = i + 1
    bid2id[r["B_ID"]] = sid
    no = r["소주제번호"]
    vrow = V.loc[no]
    n = int(vrow["대화수"] or 0)
    nkw = n == 0 and int(no) in KW
    if nkw:
        n = KW[int(no)]
    m = re.search(r"(\d+)%", r["나눈근거"])
    if r["나눈근거"] and m:
        n = round(n * int(m.group(1)) / 100)
    verb = verb_of(no, r["B_ID"])
    ex = [x.strip() for x in vrow["예시"].split(" | ") if x.strip()]
    if r["나눈근거"]:
        u = U[(U["번호"] == no) & (U["동작"] == verb)]
        if len(u):
            ex = [x.strip() for x in u.iloc[0]["예시"].split(" | ") if x.strip()]
    v1 = [int(x) for x in vrow["v1번호"].split(",") if x.strip()]
    old = OLD.get(v1[0], {}) if v1 else {}
    if not ex:
        ex = old.get("ex", [])
    links = []
    for _, e in E[E["B_ID"] == r["B_ID"]].iterrows():
        if e["메뉴경로"]:
            links.append({"p": show_path(e["메뉴경로"]), "r": e["메뉴경로"], "g": e["등급"], "w": e["근거"].replace("판단 (메뉴 이름·위치를 보고 정함)", "메뉴 이름·위치로 판단")})
    gn = int(sum(int(e) for e in E[E["B_ID"] == r["B_ID"]]["상담사안내"] if str(e).isdigit()))
    mr = M.at[no, "메뉴위치문의"] if no in M.index else ""
    subs.append({"id": sid, "bid": r["B_ID"], "big": r["대주제"], "mid": r["중주제"], "verb": verb, "name": r["하려는일"],
                 "u": r["긴급"] == "True", "n": n, "ex": ex[:5], "steps": old.get("steps", []), "faq": old.get("faq", []),
                 "docs": old.get("docs", []), "paths": [l["p"] for l in links], "links": links, "menus": [], "menu": links[0]["r"] if links else "",
                 "mr": float(mr) if mr else 0.0, "nkw": nkw, "a": "app" if r["상태"] == "바로 있음" or r["B_ID"] in APP_SHOW else "near", "gn": gn})
S = {s["id"]: s for s in subs}
# 다른 분야에도 같이 보이게 할 일 (2026-11-09 사용자 결정): 15 휴면 계좌·숨은 보험금 찾기 → 보험 분야 '내 보험 확인'에도
ALSO = {"15": ("보험", "내 보험 확인")}
for s_ in subs:
    if s_["bid"] in ALSO:
        s_["also"] = [ALSO[s_["bid"]][0]]

# 생활 사건 묶음: 참고본의 v1 번호 → 지금 하려는 일 (2개 이상 남는 것만)
v1_to_no = {int(x): no for no, r in V.iterrows() for x in r["v1번호"].split(",") if x.strip()}
events = []
for ev in OLD_EVENTS:
    ids = []
    for o in ev["subs"]:
        no = v1_to_no.get(o)
        ids += [s["id"] for s in subs if no and B.at[s["id"] - 1, "소주제번호"] == no and s["id"] not in ids]
    if len(ids) >= 2:
        events.append({"name": ev["name"], "subs": ids})
urgent = [s["id"] for s in subs if s["u"]]
BIGS = ["보험", "예금·통장", "카드", "대출", "투자·연금", "전자금융·인증"]
G = {"subs": subs, "urgent": urgent, "events": events, "bigs": BIGS}

# 전체 메뉴 탭: 분야 → 중주제(고객 말투 제목) → 하려는 일
KEYS = {"ins": "보험", "acc": "예금·통장", "card": "카드", "loan": "대출", "inv": "투자·연금", "auth": "전자금융·인증"}
NAME = {"ins": "보험", "acc": "예금·통장", "card": "카드", "loan": "대출", "inv": "투자·연금", "auth": "인증·앱 이용"}
SUBL = {"ins": "가입·보험료·내 보험", "acc": "이체·조회·증명", "card": "발급·내역·분실", "loan": "신청·상환·증명", "inv": "연금·펀드", "auth": "앱·인증서·비밀번호"}
TITLE = {"가입 상담": "보험에 가입하고 싶어요", "내 보험 확인": "내 보험을 확인하고 싶어요", "보험료": "보험료를 내거나 바꾸고 싶어요",
         "조회·증명": "거래내역·증명서를 보고 싶어요", "개설·가입": "통장·적금을 만들고 싶어요", "이체·출금": "돈을 보내거나 찾고 싶어요",
         "외환": "외화로 보내거나 바꾸고 싶어요", "분실·재발급": "통장·수표를 잃어버렸어요", "해지": "통장을 해지하고 싶어요",
         "발급": "카드를 만들고 싶어요", "이용내역·결제": "쓴 내역·결제를 보고 싶어요", "포인트·혜택": "포인트를 쓰고 싶어요", "분실·정지": "카드를 잃어버렸어요",
         "신청·한도·금리": "돈을 빌리고 싶어요", "상환·연장": "대출을 갚거나 연장하고 싶어요", "증명·조회": "대출 내역·증명서가 필요해요",
         "가입": "연금·투자 상품에 가입하고 싶어요", "환매·해지": "해지하거나 돈을 찾고 싶어요", "조회·세금": "수익·세금을 확인하고 싶어요",
         "앱·인터넷뱅킹 이용": "앱·인터넷뱅킹을 쓰고 싶어요", "인증서·보안매체": "인증서·OTP가 필요해요", "비밀번호·잠금": "로그인이 안 돼요"}
FLOW = {}
for k, big in KEYS.items():
    g = [s for s in subs if s["big"] == big]
    mids = list(dict.fromkeys(s["mid"] for s in g))
    mids.sort(key=lambda m: -sum(s["n"] for s in g if s["mid"] == m))
    FLOW[k] = {"name": NAME[k], "big": big, "sub": SUBL[k],
               "topics": [[TITLE.get(m, m), m, [s["id"] for s in sorted(g, key=lambda s: -s["n"]) if s["mid"] == m]] for m in mids]}
for b_, (big_, mid_) in ALSO.items():
    if b_ in bid2id:
        for t_ in FLOW[{v: k for k, v in KEYS.items()}[big_]]["topics"]:
            if t_[1] == mid_ and bid2id[b_] not in t_[2]:
                t_[2].append(bid2id[b_])
key_of_big = {v: k for k, v in KEYS.items()}
FREQ = [[re.sub(r"\s*\(.*?\)", "", s["name"]), key_of_big[s["big"]], s["id"]] for s in sorted(subs, key=lambda s: -s["n"])[:8]]
HARD = [s["id"] for s in sorted([s for s in subs if s["n"] >= 30 and not s["nkw"]], key=lambda s: -s["mr"])[:4]]
cover = S[HARD[0]]

# ---------------------------------------------------------------- 앱 버전: 하려는 일 → 앱 메뉴 (app_menu_1107.py, Claude 판단)
if MODE != "pc":
    from app_menu_1107 import BIGS as B6, app_link, load_app, sec6  # noqa: E402
    APP_LINK = app_link()  # Claude 초안 + AI 페르소나 상호 검토 합의 (없음 = 맞는 앱 메뉴 없음)
    APP_ROWS = load_app()  # 2차 영상으로 증권~고객센터까지 다 옮겨서 전부 넣는다 (1차 때는 증권이 일부라 뺐음)

    def app_path(t, g, i):
        return " > ".join([sec6(t, g, i), g, i]) if MODE == "app6" else " > ".join([t, g, i])
    for sub in subs:
        if not APP_LINK.get(sub["bid"]):
            sub["menu"], sub["paths"] = "", []
            continue
        t, g, i = APP_LINK[sub["bid"]]
        sub["menu"] = app_path(t, g, i)
        sub["paths"] = [sub["menu"].replace(" > ", " › ")]
    # 안쪽 화면(3단계, 2026-11-09 사용자 스크린샷·영상): 입구 메뉴에 들어가서 누를 항목. alt(입구는 못 보고 다른 메뉴에서 찾음)는 안내하지 않는다
    from app_inner_1109 import INNER, SCREEN_IS_FUNCTION, link3  # noqa: E402
    L3 = link3(APP_LINK)
    for sub in subs:
        d = L3.get(sub["bid"])
        if d and d["kind"] != "alt" and sub["menu"]:
            assert tuple(d["menu"]) == tuple(APP_LINK[sub["bid"]]), sub["bid"]
            sub["inner"], sub["chk"] = (d["inner"] or "").strip(), 1
            sub["a"] = "app"  # 앱 화면으로 그 기능을 확인했으므로 '앱에서 바로'
    # 근거 (2026-11-09): 앱판은 신한 기준이므로 상세의 근거 칸을 우리은행 메뉴 대신 신한은행·신한카드 웹 크롤링 근거로 보여 준다
    W = pd.read_csv(os.path.join(ROOT, "_메뉴", "신한웹_근거_1108.csv"), dtype=str).fillna("").set_index("B_ID")
    GR = {b: max((g for g in E.loc[E["B_ID"] == b, "등급"] if g.startswith("★")), key=len, default="") for b in E["B_ID"].unique()}
    for sub in subs:
        b = sub["bid"]
        web = W.at[b, "신한웹_메뉴"] if b in W.index else ""
        sub["web"] = [x.strip().replace("은행:", "신한은행 › ").replace("카드:", "신한카드 › ").replace(" > ", " › ") for x in web.split(";") if x.strip()]
        sub["webmemo"] = W.at[b, "메모"] if b in W.index else ""
        sub["grade"] = GR.get(b, "")

# ---------------------------------------------------------------- 참고본 코드 바꾸기
def rep(a, b, count=1):
    global html
    assert html.count(a) == count, (html.count(a), a[:80])
    html = html.replace(a, b)


html = re.sub(r'(<script id="gdata" type="application/json">).*?(</script>)', lambda m: m.group(1) + json.dumps(G, ensure_ascii=False) + m.group(2), html, count=1, flags=re.S)
html = re.sub(r"const FLOW=\{.*?\]\]\}\};\n", lambda m: "const FLOW=" + json.dumps(FLOW, ensure_ascii=False) + ";\n", html, count=1, flags=re.S)
html = re.sub(r"const FREQ=\[.*?\]\];\n", lambda m: "const FREQ=" + json.dumps(FREQ, ensure_ascii=False) + ";\n", html, count=1, flags=re.S)
html = re.sub(r"const QFIX=\{.*?\};\n", "const QFIX={};\n", html, count=1, flags=re.S)
html = re.sub(r"const VLABEL=\{.*?\};\n", lambda m: "const VLABEL=" + json.dumps(VLABEL, ensure_ascii=False) + ";\n", html, count=1, flags=re.S)
html = re.sub(r"const HARD=\[.*?\];\n", f"const HARD={json.dumps(HARD)};\n", html, count=1)
# 전체 메뉴 3단계: 줄 = 하려는 일 (상세로 바로)
rep('''${t[2].map((s,i)=>`<button class="r3" data-a data-row="${esc(s)}"><span class="t"><i>${i+1}</i><span class="n">${esc(s)}</span>${CHEV}</span></button>`).join('')}''',
    '''${t[2].map((s,i)=>`<button class="r3" data-a data-row="${s}"><span class="t"><i>${i+1}</i><span class="n">${esc(cleanName(SUB[s].name))}</span>${CHEV}</span></button>`).join('')}''')
rep('''if(b.dataset.row){const c=FLOW[st.cat],t=c.topics[st.topic];return openRowPage(c,t,b.dataset.row)}''',
    '''if(b.dataset.row){const c=FLOW[st.cat],t=c.topics[st.topic];return openDetail(+b.dataset.row,`${c.name} › ${t[1]} › ${cleanName(SUB[+b.dataset.row].name)}`)}''')
rep('''if(b.dataset.fk){const c=FLOW[b.dataset.fk];const t=c.topics.find(x=>x[2].includes(b.dataset.fr));return openRowPage(c,t,b.dataset.fr)}''',
    '''if(b.dataset.fk){return openDetail(+b.dataset.fr)}''')
rep('''ids:(bs.big==='예금·통장'&&bs.verb==='돈 보내기·찾기')?[61,62,57,58,59,60,63,64]:G.subs.filter(s=>s.big===bs.big&&s.verb===bs.verb).map(s=>s.id)''',
    '''ids:G.subs.filter(s=>(s.big===bs.big||(s.also||[]).includes(bs.big))&&s.verb===bs.verb).map(s=>s.id)''')
rep('''function verbsOf(big){const o=[];G.subs.forEach(s=>{if(s.big===big&&!o.includes(s.verb))o.push(s.verb)});return o}''',
    '''function verbsOf(big){const o=[];G.subs.forEach(s=>{if((s.big===big||(s.also||[]).includes(big))&&!o.includes(s.verb))o.push(s.verb)});return o}''')
rep('''openDetail(18)''', f'''openDetail({cover["id"]})''')
cover_name = re.sub(r"\s*\(.*?\)", "", cover["name"])
rep('''보장 범위·보상 금액 문의라면 바로가기''', cover_name + " 찾고 있다면 바로가기")
# 가까운 메뉴 (딱 맞는 메뉴는 없지만 시작할 메뉴가 있음)
rep('''const ACT={app:['앱에서 바로','#E6F4EA','#008E24'],''', '''const ACT={app:['앱에서 바로','#E6F4EA','#008E24'],near:['가까운 메뉴','#EEF3FF','#3D5AC0'],''')
rep(''' visit:{border:'#F3C5C9',''',
    ''' near:{border:'#C9D5F5',ic:'<svg width="22" height="22" viewBox="0 0 22 22" fill="none" stroke="#3D5AC0" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8.5"/><path d="M14.5 7.5l-2 5-5 2 2-5z"/></svg>',h:'가까운 메뉴로 안내해요',p:'딱 맞는 메뉴는 없지만, 이 메뉴에서 시작할 수 있어요.',primary:'이 메뉴로 가기',ghost:['상담 연결']},
 visit:{border:'#F3C5C9',''')
# 상세: 메뉴 안내 문장, 연결된 메뉴(근거 등급), 근거 줄
rep('''if(s.a==='app'&&(s.paths[0]||s.menus[0]))p=s.paths[0]?`‘${esc(s.paths[0])}’ 메뉴에서 할 수 있어요.`:`‘${esc(s.menus[0])}’ 메뉴에서 할 수 있어요.`;''',
    '''if(s.a==='app'&&s.paths[0])p=`‘${esc(s.paths[0])}’ 메뉴에서 할 수 있어요.`;
 if(s.a==='near'&&s.paths[0])p=`딱 맞는 메뉴는 없지만, ‘${esc(s.paths[0])}’ 메뉴에서 시작할 수 있어요.`;
 if(s.inner&&s.paths[0])p=`‘${esc(s.paths[0])}’ 메뉴에 들어가서<br>‘${esc(s.inner)}’ 항목을 누르세요.`;
 else if(s.chk&&s.paths[0])p=`‘${esc(s.paths[0])}’ 메뉴를 누르면 바로 할 수 있어요.`;''')
rep('''if(id===61)p='서류를 준비해서 방문을 예약하세요.<br>받는 분이 동의하면 돈을 돌려받을 수 있어요.';
 else if(s.steps[0])p+=`<br>먼저 ‘${esc(s.steps[0])}’부터 하면 돼요.`;''', '')
rep('''const steps=id===61?['자금반환 요청 접수','콜센터에 연락해서 상황 알리기','받는 분이 동의하면 돌려받기']:s.steps;''',
    '''const steps=s.steps;
 acc.push(['연결된 메뉴',`<ul class="qlist">${s.links.map(l=>`<li><b>${esc(l.p)}</b><br><small style="color:#6B7684">${esc(l.g)} · ${esc(l.w)}</small></li>`).join('')}</ul>`,true]);''')
rep('''근거: 비슷한 상담 ${s.n}건 · 안내 라벨 ${s.gn}건''', '''근거: 비슷한 상담 ${s.n}건${s.nkw?'(낱말로 센 대략값)':''} · 상담사가 이 메뉴를 안내한 상담 ${s.gn}건''')
rep('''<small>비슷한 상담 ${s.n}건을 바탕으로 정리했어요</small>''', '''<small>비슷한 상담 ${s.nkw?'약 ':''}${s.n}건을 바탕으로 정리했어요</small>''')
# '찾기 어려운 메뉴' 막대 = 상담사가 앱 메뉴 위치를 안내한 비율 (고객이 물은 비율이 아님)
rep('''많은 분들이 찾기 어렵다고 느낀 메뉴예요''', '''상담사가 메뉴 위치를 가장 많이 알려 준 일이에요''')
# 길잡이 탭 문구: 동사 = 고객이 실제로 말한 동작
rep('''<p>지금까지의 고객님들의 상담 데이터를 분석해<br>원하는 결과로 바로 안내해드려요</p>''',
    '''<p>고객님들이 상담에서 실제로 한 말을 분석해<br>하려는 일의 메뉴로 바로 안내해드려요</p>''')
# ---------------------------------------------------------------- 전체 메뉴 탭 = 실제 은행 메뉴
from link_common_1106 import load_nodes  # noqa: E402
SECS = [("개인", "개인"), ("금융상품", "금융상품"), ("카드", "우리카드 개인"), ("고객광장", "고객광장(상세)"), ("기타", "기타서비스")]
tree = {raw: [] for _, raw in SECS}
idx = {}
for nd in load_nodes():
    if nd["section"] not in tree:
        continue
    segs = nd["path"].split(" > ")
    node = {"n": segs[-1], "p": nd["path"], "c": []}
    parent = idx.get(" > ".join(segs[:-1]))
    (parent["c"] if parent else tree[nd["section"]]).append(node)
    idx[nd["path"]] = node
LINK = {}
for sub in subs:
    for l in sub["links"]:
        LINK.setdefault(l["r"], []).append(sub["id"])
MDATA = {"secs": [{"name": nm, "raw": raw, "nodes": tree[raw]} for nm, raw in SECS], "link": LINK, "total": len(idx)}
html = html.replace('<script id="gdata"', '<script id="mdata" type="application/json">' + json.dumps(MDATA, ensure_ascii=False) + '</script>\n<script id="gdata"', 1)

MENU_HTML = """<section class="view tabhide" id="vAll" aria-label="전체 메뉴">
     <div class="scroll" id="menuScroll">
      <div class="ghead rise" style="--d:0"><h1>전체 메뉴</h1><p id="tmSub"></p></div>
      <button class="search tm-search rise" style="--d:1" data-toast="검색 화면은 아직 디자인 전이에요"><svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="#8B95A1" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="8.5" cy="8.5" r="6.5"/><path d="m13.5 13.5 4 4"/></svg>메뉴 이름으로 찾기</button>
      <div class="tm-secs rise" style="--d:2" id="tmSecs"></div>
      <div class="tm-body rise" style="--d:3"><nav class="tm-left" id="tmLeft"></nav><div class="tm-right" id="tmRight"></div></div>
      <div class="endpad"></div>
     </div>
    </section>"""
html = re.sub(r'<section class="view tabhide" id="vAll" aria-label="전체 메뉴">.*?</section>', lambda m: MENU_HTML, html, count=1, flags=re.S)

MENU_CSS = """
/* 전체 메뉴 = 실제 은행 메뉴 */
.tm-search{margin:16px 24px 0;width:calc(100% - 48px)}
.tm-secs{display:flex;gap:6px;padding:16px 24px 12px;overflow-x:auto;scrollbar-width:none}
.tm-secs::-webkit-scrollbar{display:none}
.tm-sec{flex:none;border:0;background:#EEF1EE;color:#4E5968;border-radius:18px;padding:7px 14px;font:inherit;font-size:14px;font-weight:600;cursor:pointer}
.tm-sec.on{background:#233027;color:#fff}
.tm-body{display:flex;align-items:stretch;background:#fff;border-top:1px solid #EEF1EE;min-height:620px}
.tm-left{width:104px;flex:none;background:#F5F7F5;padding:4px 0}
.tm-l1{display:block;width:100%;border:0;background:none;text-align:left;padding:13px 14px;font:inherit;font-size:14px;line-height:1.3;color:#6B7684;cursor:pointer}
.tm-l1.on{background:#fff;color:#008E24;font-weight:700}
.tm-right{flex:1;min-width:0;padding:8px 18px 24px}
.tm-h{font-size:17px;font-weight:700;color:#233027;margin:10px 0 4px}
.tm-g{padding:4px 0 10px;border-bottom:1px solid #F0F2F0}
.tm-g:last-child{border-bottom:0}
.tm-gh{display:block;width:100%;border:0;background:none;text-align:left;padding:12px 0 4px;font:inherit;font-size:13px;font-weight:700;color:#008E24;cursor:pointer}
.tm-i{display:block;width:100%;border:0;background:none;text-align:left;padding:7px 0;font:inherit;font-size:15px;line-height:1.35;color:#233027;cursor:pointer}
.tm-page{margin:6px 24px 0;background:#fff;border:1px dashed #C9D4CB;border-radius:18px;padding:18px 18px 16px}
.tm-page b{color:#233027}
.tm-page p{margin:6px 0 0;font-size:14px;line-height:21px;color:#6B7684}
.tm-depth{display:flex;flex-wrap:wrap;gap:4px;margin-top:12px}
.tm-depth span{background:#F2F4F6;border-radius:8px;padding:4px 8px;font-size:12px;color:#4E5968}
.tm-depth span:last-child{background:#E6F4EA;color:#008E24;font-weight:700}
.tm-stat{display:block;margin-top:6px;font-size:12px;font-weight:600;color:#008E24}
"""
_i = html.rindex("</style>")                       # 본 스타일 블록 끝에 붙인다 (맨 앞 작은 <style> 이 아니라)
html = html[:_i] + MENU_CSS + html[_i:]

MENU_JS = r"""/* ---------- 전체 메뉴: 실제 은행 메뉴 (크롤링 그대로) ---------- */
const EASE='cubic-bezier(.32,.72,0,1)',RISE='cubic-bezier(.2,.8,.2,1)';
const MT=JSON.parse($('#mdata').textContent);
const SECNAME=Object.fromEntries(MT.secs.map(s=>[s.raw,s.name]));
const ms={sec:0,l1:0};
$('#tmSub').innerHTML=`은행 앱의 실제 메뉴를 그대로 옮겼어요<br>메뉴 ${MT.total.toLocaleString()}개 · 최대 4단계`;
function renderMenu(){
 const sec=MT.secs[ms.sec],l1=sec.nodes[ms.l1]||sec.nodes[0];
 $('#tmSecs').innerHTML=MT.secs.map((s,i)=>`<button class="tm-sec${i===ms.sec?' on':''}" data-msec="${i}">${esc(s.name)}</button>`).join('');
 $('#tmLeft').innerHTML=sec.nodes.map((n,i)=>`<button class="tm-l1${i===ms.l1?' on':''}" data-ml1="${i}">${esc(n.n)}</button>`).join('');
 const g=l1.c||[];
 $('#tmRight').innerHTML=`<div class="tm-h">${esc(l1.n)}</div>`+(g.length?g.map(x=>`<div class="tm-g"><button class="tm-gh" data-mp="${esc(x.p)}">${esc(x.n)}</button>${(x.c||[]).map(y=>`<button class="tm-i" data-mp="${esc(y.p)}">${esc(y.n)}</button>`).join('')}</div>`).join(''):`<button class="tm-i" data-mp="${esc(l1.p)}">${esc(l1.n)}</button>`);
}
$('#vAll').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
 if(b.dataset.msec!=null){ms.sec=+b.dataset.msec;ms.l1=0;renderMenu()}
 else if(b.dataset.ml1!=null){ms.l1=+b.dataset.ml1;renderMenu()}
 else if(b.dataset.mp)openMenuPage(b.dataset.mp)});
function openMenuPage(path){
 const seg=path.split(' > '),disp=[SECNAME[seg[0]]||seg[0],...seg.slice(1)];
 const linked=(MT.link[path]||[]).map(i=>SUB[i]).filter(Boolean);
 const v=makeView(`${BACK}<div class="phead rise" style="--d:1"><div class="crumb">전체 메뉴 › ${esc(disp.slice(0,-1).join(' › '))}</div><h1>${esc(seg.at(-1))}</h1></div>
  <div class="tm-page rise" style="--d:2"><b>실제 앱에서는 이 메뉴 화면이 열려요</b><p>전체 메뉴에서 ${disp.length}번을 골라 들어와야 하는 곳이에요.</p>
   <div class="tm-depth">${disp.map(x=>`<span>${esc(x)}</span>`).join('')}</div></div>
  ${linked.length?`<div class="dsec rise" style="--d:3">금융 길잡이에서는 이 일로 바로 와요</div><div class="slist">${linked.map((s,i)=>`<button class="scard rise" style="--d:${4+i}" data-sub="${s.id}"><span class="t"><b>${s.u?'<em>급해요 · </em>':''}${esc(cleanName(s.name))}</b><q>${esc(quoteOf(s))}</q><small class="tm-stat">비슷한 상담 ${s.nkw?'약 ':''}${s.n}건${s.mr>=.1?` · 그중 ${Math.round(s.mr*100)}%는 상담사가 앱 메뉴 위치를 안내했어요`:''}</small></span>${CHEV}</button>`).join('')}</div>`:''}`);
 push(v);
}
"""
# CSS 에도 같은 이름의 주석이 있으므로 스크립트 부분에서만 바꾼다
_k = html.index("const $=s=>document.querySelector(s);")
_js, _n = re.subn(r"/\* ---------- 전체 메뉴: 한 페이지 3단계 ---------- \*/.*?(?=/\* ---------- 금융 길잡이 ---------- \*/)", lambda m: MENU_JS + "\n", html[_k:], count=1, flags=re.S)
assert _n == 1
html = html[:_k] + _js
rep("""if(t==='all'&&top_()===$('#vAll')){if(st.step===1)renderFlow();riseIn(140);if(!reduce)[$('#flowBack'),...(st.step>1?[$('#flowTitle'),$('#path')]:[])].forEach((el,i)=>el.animate([{opacity:0,transform:'translateY(22px)'},{opacity:1,transform:'none'}],{duration:560,delay:i*55,easing:RISE,fill:'backwards'}))}""",
    """if(t==='all'&&top_()===$('#vAll'))renderMenu();""")
rep("""renderFlow();drawBuilder(false);setNav('home');""", """renderMenu();drawBuilder(false);setNav('home');""")
# 상세의 '이 메뉴로 바로 가기' → 실제 메뉴 화면
rep("""<button class="primary" data-toast="시안이라 실제로 연결하지는 않아요">${k.primary}</button>""",
    """<button class="primary" ${s.menu?`data-menu="${esc(s.menu)}"`:'data-toast="시안이라 실제로 연결하지는 않아요"'}>${k.primary}</button>"""
    .replace("시안이라 실제로 연결하지는 않아요", "시안이라 실제로 연결하지는 않아요" if MODE == "pc" else "앱에서 바로 가는 메뉴가 없어요. 상담으로 연결해 드려요"))
rep("""if(b.dataset.sub)return openDetail(+b.dataset.sub,b.dataset.crumb||null);""",
    """if(b.dataset.menu)return openMenuPage(b.dataset.menu);
 if(b.dataset.sub)return openDetail(+b.dataset.sub,b.dataset.crumb||null);""")
# ---------------------------------------------------------------- 앱 버전: 전체 메뉴 탭 = 모바일 앱 메뉴 (화면 영상에서 옮김)
if MODE != "pc":
    ICON = {"보험": "ins", "예금·통장": "acc", "카드": "card", "대출": "loan", "투자·연금": "inv", "전자금융·인증": "auth", "은행": "acc", "증권": "inv", "혜택": "card", "상품": "acc", "고객센터": "auth"}
    tab_of = (lambda t, g, i: sec6(t, g, i)) if MODE == "app6" else (lambda t, g, i: t)
    order = B6 if MODE == "app6" else list(dict.fromkeys(t for t, _, _ in APP_ROWS))
    tabs = []
    for tname in order:
        groups = {}
        for t, g, i in APP_ROWS:
            if tab_of(t, g, i) == tname:
                groups.setdefault(g, []).append({"n": i, "p": app_path(t, g, i)})
        if groups:
            tabs.append({"name": tname, "groups": [{"name": g, "items": it} for g, it in groups.items()]})
    LINKA = {}
    for sub in subs:
        if sub["menu"]:
            LINKA.setdefault(sub["menu"], []).append(sub["id"])
    ORIG = {app_path(t, g, i): " > ".join([t, g, i]) for t, g, i in APP_ROWS if sec6(t, g, i)} if MODE == "app6" else {}
    INA = {}  # 메뉴 화면에 보일 안쪽 항목: 경로 → [[묶음, 항목, [이 항목으로 안내하는 하려는 일 id]]]
    for (t, g, i), items in INNER.items():
        if MODE == "app6" and not sec6(t, g, i):
            continue
        key = app_path(t, g, i)
        INA[key] = [[gg, it.strip(), [s["id"] for s in subs if s["menu"] == key and s.get("inner") == it.strip()]] for gg, it in items]
    SCR = {app_path(*k): v for k, v in SCREEN_IS_FUNCTION.items() if MODE != "app6" or sec6(*k)}
    MDATA_A = {"mode": MODE, "tabs": tabs, "link": LINKA, "orig": ORIG, "icons": ICON, "inner": INA, "screen": SCR,
               "total": sum(len(g["items"]) for t in tabs for g in t["groups"])}  # 6섹션판은 6개 대주제 밖(혜택 등) 메뉴를 뺀 수
    html = re.sub(r'(<script id="mdata" type="application/json">).*?(</script>)', lambda m: m.group(1) + json.dumps(MDATA_A, ensure_ascii=False) + m.group(2), html, count=1, flags=re.S)

    APP_HTML = """<section class="view tabhide" id="vAll" aria-label="전체 메뉴">
     <div class="scroll" id="menuScroll">
      <div class="am-head"><button class="search am-search" data-toast="검색 화면은 아직 디자인 전이에요"><svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="#8B95A1" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="8.5" cy="8.5" r="6.5"/><path d="m13.5 13.5 4 4"/></svg>상품, 메뉴, 혜택 등을 검색해보세요</button></div>
      <div class="am-tabs" id="amTabs"></div>
      <div id="amBody"></div>
      <div class="endpad"></div>
     </div>
    </section>"""
    html = re.sub(r'<section class="view tabhide" id="vAll" aria-label="전체 메뉴">.*?</section>', lambda m: APP_HTML, html, count=1, flags=re.S)

    APP_CSS = """
/* 전체 메뉴 = 모바일 앱 메뉴 (화면 영상에서 옮김) */
#menuScroll{position:relative}
.am-head{padding:22px 20px 6px}
.am-search{margin:0;width:100%}
.am-tabs{position:sticky;top:0;z-index:3;display:flex;gap:2px;overflow-x:auto;scrollbar-width:none;background:#fff;padding:8px 12px 0;border-bottom:1px solid #EAEDEF}
.am-tabs::-webkit-scrollbar{display:none}
.am-tab{flex:none;display:flex;align-items:center;gap:6px;border:0;background:none;padding:8px 10px 11px;font:inherit;font-size:16px;font-weight:600;color:#6B7684;border-bottom:2px solid transparent;cursor:pointer}
.am-tab svg{flex:none}
.am-tab.on{color:#191F28;border-bottom-color:#191F28}
.am-sec{background:#fff;margin-top:10px;padding:18px 0 6px}
.am-sh{display:flex;align-items:center;gap:8px;padding:0 20px 10px;font-size:20px;font-weight:700;color:#191F28}
.am-chips{position:sticky;top:50px;z-index:2;background:#fff;display:flex;gap:8px;overflow-x:auto;scrollbar-width:none;padding:8px 20px 12px}
.am-chips::-webkit-scrollbar{display:none}
.am-chip{flex:none;border:1px solid #E5E8EB;background:#F9FAFB;color:#4E5968;border-radius:20px;padding:8px 15px;font:inherit;font-size:14px;font-weight:600;cursor:pointer}
.am-chip.on{background:#2B3445;color:#fff;border-color:#2B3445}
.am-g{padding:4px 20px 10px;border-bottom:1px solid #F0F2F4}
.am-g:last-child{border-bottom:0}
.am-gh{font-size:13px;color:#8B95A1;margin:12px 0 0}
.am-i{display:block;width:100%;border:0;background:none;text-align:left;padding:14px 0;font:inherit;font-size:17px;font-weight:600;color:#333D4B;cursor:pointer}
.am-in{margin:6px 24px 0;background:#fff;border-radius:18px;padding:4px 18px 8px}
.am-ing{font-size:12px;color:#8B95A1;margin:14px 0 2px}
.am-ii{padding:10px 0;font-size:15px;line-height:1.35;color:#333D4B;border-bottom:1px solid #F2F4F6}
.am-ii:last-child{border-bottom:0}
.am-ii.on{color:#008E24;font-weight:700}
.am-ii small{display:block;margin-top:2px;font-size:12px;font-weight:500;color:#6B7684}
"""
    _i = html.rindex("</style>")
    html = html[:_i] + APP_CSS + html[_i:]

    APP_JS = r"""/* ---------- 전체 메뉴: 모바일 앱 메뉴 (화면 영상에서 옮김) ---------- */
const EASE='cubic-bezier(.32,.72,0,1)',RISE='cubic-bezier(.2,.8,.2,1)';
const MT=JSON.parse($('#mdata').textContent);
let menuBuilt=false;
const tabIcon=(n,sz)=>MT.icons[n]?icon(MT.icons[n],sz):'';
function renderMenu(){
 if(menuBuilt)return;menuBuilt=true;
 $('#amTabs').innerHTML=MT.tabs.map((t,i)=>`<button class="am-tab${i?'':' on'}" data-at="${i}">${tabIcon(t.name,22)}${esc(t.name)}</button>`).join('');
 $('#amBody').innerHTML=MT.tabs.map((t,i)=>`<section class="am-sec" id="am-s${i}"><div class="am-sh">${tabIcon(t.name,28)}${esc(t.name)}</div><div class="am-chips">${t.groups.map((g,j)=>`<button class="am-chip${j?'':' on'}" data-ag="${i}-${j}">${esc(g.name)}</button>`).join('')}</div>${t.groups.map((g,j)=>`<div class="am-g" id="am-g${i}-${j}"><div class="am-gh">${esc(g.name)}</div>${g.items.map(x=>`<button class="am-i" data-mp="${esc(x.p)}">${esc(x.n)}</button>`).join('')}</div>`).join('')}</section>`).join('');
}
function amY(el){const sc=$('#menuScroll');let y=0,n=el;while(n&&n!==sc){y+=n.offsetTop;n=n.offsetParent}return y}  // 화면 배율(zoom)과 무관한 위치
function amGo(el,off){$('#menuScroll').scrollTo({top:amY(el)-off,behavior:reduce?'auto':'smooth'})}
$('#menuScroll').addEventListener('scroll',()=>{const sc=$('#menuScroll');let cur=0;
 MT.tabs.forEach((t,i)=>{const e=$('#am-s'+i);if(e&&amY(e)-sc.scrollTop<=60)cur=i});
 document.querySelectorAll('.am-tab').forEach((b,i)=>b.classList.toggle('on',i===cur));
 let cg=0;MT.tabs[cur].groups.forEach((g,j)=>{const e=$('#am-g'+cur+'-'+j);if(e&&amY(e)-sc.scrollTop<=120)cg=j});
 document.querySelectorAll('#am-s'+cur+' .am-chip').forEach((b,j)=>b.classList.toggle('on',j===cg))},{passive:true});
$('#vAll').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
 if(b.dataset.at!=null)amGo($('#am-s'+b.dataset.at),50);
 else if(b.dataset.ag){const ij=b.dataset.ag.split('-');amGo($('#am-g'+ij[0]+'-'+ij[1]),108)}
 else if(b.dataset.mp)openMenuPage(b.dataset.mp)});
function openMenuPage(path){
 const seg=path.split(' > '),orig=MT.orig[path];
 const linked=(MT.link[path]||[]).map(i=>SUB[i]).filter(Boolean);
 const v=makeView(`${BACK}<div class="phead rise" style="--d:1"><div class="crumb">전체 메뉴 › ${esc(seg.slice(0,-1).join(' › '))}</div><h1>${esc(seg.at(-1))}</h1></div>
  <div class="tm-page rise" style="--d:2"><b>실제 앱에서는 이 메뉴 화면이 열려요</b><p>전체 메뉴에서 ${MT.mode==='app6'?'대주제':'탭'} → 분류 → 메뉴 순서로 찾아 들어오는 곳이에요.${orig&&orig!==path?`<br>원래 앱에서는 ‘${esc(orig.split(' > ').join(' › '))}’에 있어요.`:''}</p>
   <div class="tm-depth">${seg.map(x=>`<span>${esc(x)}</span>`).join('')}</div>${MT.screen[path]?`<p>이 화면에서 바로: ${esc(MT.screen[path])}</p>`:''}</div>
  ${MT.inner[path]?`<div class="dsec rise" style="--d:3">이 화면 안 메뉴 <small style="font-weight:500;color:#8B95A1">(앱 화면을 보고 옮김)</small></div><div class="am-in rise" style="--d:3">${(()=>{let g0='',h='';for(const [g,n,ids] of MT.inner[path]){if(g&&g!==g0)h+=`<div class="am-ing">${esc(g)}</div>`;g0=g;h+=`<div class="am-ii${ids.length?' on':''}">${esc(n)}${ids.length?`<small>길잡이: ${ids.map(i=>esc(cleanName(SUB[i].name))).join(' · ')}</small>`:''}</div>`}return h})()}</div>`:''}
  ${linked.length?`<div class="dsec rise" style="--d:3">금융 길잡이에서는 이 일${linked.length>1?` ${linked.length}가지`:''}로 바로 와요</div><div class="slist">${linked.map((s,i)=>`<button class="scard rise" style="--d:${4+Math.min(i,8)}" data-sub="${s.id}"><span class="t"><b>${s.u?'<em>급해요 · </em>':''}${esc(cleanName(s.name))}</b><q>${esc(quoteOf(s))}</q><small class="tm-stat">비슷한 상담 ${s.nkw?'약 ':''}${s.n}건${s.mr>=.1?` · 그중 ${Math.round(s.mr*100)}%는 상담사가 앱 메뉴 위치를 안내했어요`:''}</small></span>${CHEV}</button>`).join('')}</div>`:''}`);
 push(v);
}
"""
    _k = html.index("const $=s=>document.querySelector(s);")
    _js, _n = re.subn(r"/\* ---------- 전체 메뉴: 실제 은행 메뉴 \(크롤링 그대로\) ---------- \*/.*?(?=/\* ---------- 금융 길잡이 ---------- \*/)", lambda m: APP_JS + "\n", html[_k:], count=1, flags=re.S)
    assert _n == 1
    html = html[:_k] + _js
    # 상세 화면: 연결된 메뉴 목록은 인터넷뱅킹(우리은행) 근거라고 밝힌다
    _old = """acc.push(['연결된 메뉴',`<ul class="qlist">${s.links.map(l=>`<li><b>${esc(l.p)}</b><br><small style="color:#6B7684">${esc(l.g)} · ${esc(l.w)}</small></li>`).join('')}</ul>`,true]);"""
    assert html.count(_old) == 1
    html = html.replace(_old, """acc.push(['이 연결의 근거',`<ul class="qlist">${s.chk?'<li><b>앱 화면으로 확인한 메뉴예요</b><br><small style="color:#6B7684">신한 슈퍼SOL 화면을 직접 찍어 기능을 확인했어요</small></li>':''}<li><b>상담 근거 ${esc(s.grade||'없음')}</b><br><small style="color:#6B7684">비슷한 상담 ${s.nkw?'약 ':''}${s.n}건 · 상담사가 이 일의 메뉴를 안내한 상담 ${s.gn}건</small></li>${(s.web||[]).map(w=>`<li><b>${esc(w)}</b><br><small style="color:#6B7684">신한 웹에서 같은 기능을 하는 메뉴</small></li>`).join('')}${(s.web||[]).length?'':`<li><b>신한 웹에는 이 일을 하는 메뉴가 없어요</b><br><small style="color:#6B7684">${esc(s.webmemo||'')}</small></li>`}</ul>`,true]);""", 1)
    print("앱 메뉴", len(APP_ROWS), "| 탭", [t["name"] for t in tabs], "| 연결된 앱 메뉴", len(LINKA),
          "| 안쪽 안내", sum(1 for s in subs if s.get("inner")), "| 화면 확인", sum(1 for s in subs if s.get("chk") and not s.get("inner")))
open(OUT, "w", encoding="utf-8").write(html)
print("전체 메뉴", MDATA["total"], "개 | 연결된 메뉴 경로", len(LINK))
print("하려는 일", len(subs), "| 급해요", len(urgent), "| 생활 사건", [e["name"] for e in events], "| 찾기 어려움", [S[i]["name"] for i in HARD],
      "| 바로가기", cover["name"], "|", round(os.path.getsize(OUT) / 1024), "KB")
print("손으로 고친 동사", len([b for b in VERB_FIX if b in bid2id]), "개 | 낱말 대략값", [s["name"] for s in subs if s["nkw"]])
for big in BIGS:
    vs = {}
    for s in subs:
        if s["big"] == big:
            vs.setdefault(VLABEL[s["verb"]], []).append(s["name"][:14])
    print(big, {k: len(v) for k, v in vs.items()})
