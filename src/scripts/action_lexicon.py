"""동작 사전 v2 (2026-11-07). action_extract_1106.py 와 subtopic_draft_v21_1106.py 가 함께 쓴다.
규칙 설명은 action_extract_1106.py 맨 위 설명 2단계를 본다. v1(2026-11-06)은 action_lexicon_1106판.py.

v2 에서 고친 것 (동작 확인 1차 100건, 사람1 기준 합의 → _동작/동작확인_결과.md)
 1 과거 관형형 버그: kiwi 는 관형 어미를 'ᆫ'(받침 자모)로 쓴다. v1 은 'ㄴ'만 봐서 '해약된·가입한'이 과거로 안 걸렸다.
   '발급받은'처럼 명사 + 받 + 은 도 과거로 본다.
 2 정보 질문: '얼마·뭔가요·왜·수수료·차이·~에 대해 문의'처럼 묻는 말이 있고 '하고 싶다·해 주세요·하려고' 같은 원하는 말이 없으면,
   동작 명사로만 잡힌 동작(한도·증명서·송금 …)은 질문의 주제일 뿐이라 뺀다 (→ 알아보기). 잃어버림·돌려받기·받기·보기는 빼지 않는다.
 3 '안 되나요 / 안 되나 봐요 / 안 되는 거예요'처럼 묻는 꼴은 오류 신고가 아니라 가능 여부 질문 → 안 될 때로 세지 않는다.
 4 머리 명사 규칙 예외: 뒤 명사가 문의·방법·절차·요청·관련·가능·여부·신청·접수면 앞 명사(변경문의, 가입문의, 확인 방법)를 동작으로 센다.
 5 '해야 되나요 / 해야 하나요'(필요 여부 질문)는 원하는 동작이 아니다.
 6 낱말: 돌리(의자를 돌리다) 빼고 '돌려 받/주'로, 이전·보장은 '하다·되다·받다'가 붙을 때만, 일시·분할·만기 상환(상환 방식 이름)과
   자동이체의 '이체'는 보내기·갚기에서 빼고 자동이체는 내기로, 이자·보험료 '출금해 주세요'는 돈 찾기가 아님, 여권 발급은 떼기가 아님,
   '보험 처리'는 받기, 갱신은 늘리기(기간) (사람1 판정).
"""
import re

# ---------------------------------------------------------------- 동작 사전
# 이름은 고객이 쓰는 말(동사)로 붙였다. 순서 = 대표 동작을 고를 때의 우선순위(구체적인 것 먼저).
# nouns: 동작 명사, verbs: 동사 어간, regex: 표현, context: regex 가 걸릴 때 함께 있어야 하는 낱말, anti: 있으면 이 동작으로 세지 않는 낱말
ACTIONS = {
    "잃어버림·막기": dict(nouns={"분실", "도난", "정지", "지급정지", "사고신고", "분실신고", "신고"}, verbs={"잃어버리", "잃", "도난당하"}, past_ok=True),
    "잘못 보낸 돈 돌려받기": dict(nouns={"반환", "착오송금", "회수"}, verbs={"돌려받"}, past_ok=True,
                          regex=r"잘못\s*(보내|보냈|송금|이체|입금)|다른\s*(사람|계좌)(에게|으로|로)\s*(보내|보냈|송금|이체|입금)|돌려\s*(받|주)"),
    "안 될 때(오류·잠김)": dict(nouns={"오류", "에러", "장애", "잠김", "먹통"}, verbs={"잠기", "막히", "틀리"}, past_ok=True,
                          regex=r"(안\s*(돼|되|됩|됐|들어가|열리|넘어가)|되지\s*않|못\s*(하|들어가)|뜨(네|는데|고|면|요|더라|길래)|떠(서|요|있)|떴)",
                          context=r"앱|어플|로그인|이체|접속|인증서|비밀번호|비번|홈페이지|ATM|에이티엠|출금|결제|화면|프로그램|설치|조회|OTP|인터넷|뱅킹|카드|송금|입금"),
    "없애기(해지·해제·취소)": dict(nouns={"해지", "해약", "탈퇴", "해제", "취소", "철회", "환매"}, verbs={"없애", "끊"}),
    "떼기·발급받기": dict(nouns={"발급", "재발급", "증명서", "확인서", "출력", "인쇄", "사본", "증명"}, verbs={"떼", "뽑"}, anti=r"여권"),
    "바꾸기(변경)": dict(nouns={"변경", "수정", "정정", "이전", "설정", "재설정", "전환"}, verbs={"바꾸", "옮기", "고치"}),
    "늘리기·줄이기(한도·기간)": dict(nouns={"한도", "연장", "상향", "하향", "증액", "감액", "갱신"}, verbs={"늘리", "올리", "줄이", "낮추"}),
    "만들기(가입·개설·신청)": dict(nouns={"가입", "개설", "신규", "신청", "등록"}, verbs={"만들", "만드", "들", "저금"}),
    "보내기(이체·송금)": dict(nouns={"이체", "송금", "입금", "계좌이체"}, verbs={"보내", "넣"}),
    "돈 찾기(출금)": dict(nouns={"출금", "인출"}, verbs={"빼"}, anti=r"이자|보험료"),
    "내기·갚기(납부·상환)": dict(nouns={"납부", "납입", "상환", "결제", "연체", "자동이체"}, verbs={"갚"},
                          regex=r"자동\s*이체",
                          # soft: 정보 질문이면 빼는 표현 (이자 납입을 해야 하나요? 이유가 무엇인가요)
                          soft=r"(이자|보험료|원금|요금|세금|할부금?|카드\s*값|대금)\S{0,2}\s*(내(려|고|야|면|는|요|기|겠|드)|낼|납부|납입)(?!\s*(내역|증명|확인|액|금액))"),
    "받기(청구·보상)": dict(nouns={"청구", "보상", "접수", "보험금", "지급", "환급", "배상", "보장"}, verbs=set(), regex=r"(보험|보상)\s*처리|공제\s*(를\s*)?받"),
    "보기(조회·확인)": dict(nouns={"조회", "내역", "잔액", "잔고", "확인"}, verbs={"알아보"},
                       # '알 수 있나요 / 확인 가능한가요'는 대상이 계좌·내역·잔액일 때 조회로 본다
                       regex=r"알\s*수\s*있|알고\s*싶|확인\s*(가능|할\s*수|하고\s*싶|하려|해\s*주|부탁)",
                       context=r"계좌|내역|잔액|잔고|번호|입금|출금|거래|이체|송금|결제|금액"),
}
ASK = "알아보기(질문)"
# 메뉴·장소를 못 찾았다는 직접 신호. 동작과 따로 센다 (문제의식 근거: 고객이 위치를 묻는 비율)
WHERE = re.compile(r"못\s*찾|찾을\s*수\s*(가\s*)?없|안\s*보이|어디(에|서|에서|로)\s*\S{0,6}(있|하|해|확인|신청|들어가|발급|조회|찾)|메뉴|어느\s*(화면|메뉴|곳|쪽)")
ORDER = list(ACTIONS) + [ASK]
for a in ACTIONS.values():
    for k in ("regex", "context", "anti", "soft"):
        a[k] = re.compile(a[k]) if a.get(k) else None
NOUN_TAGS = {"NNG", "NNP", "XR"}
VERB_TAGS = {"VV", "VA", "VV-I", "VV-R", "VA-I", "VA-R"}

HEAD_OK = {"문의", "방법", "절차", "요청", "관련", "가능", "여부", "신청", "접수"}   # 이 명사 앞의 동작 명사는 꾸밈말이 아니라 동작
NEED_VERB = {"이전", "보장"}                                                       # 하다·되다·받다가 붙을 때만 동작 (6개월 이전, 보장 중)
EXCLUDE_PREV = {"상환": {"일시", "분할", "균등", "원리금", "거치", "만기"}, "이체": {"자동"}}   # 앞 명사가 이것이면 세지 않음
NOT_WANT_ACTIONS = {"늘리기·줄이기(한도·기간)", "떼기·발급받기", "보내기(이체·송금)", "돈 찾기(출금)", "내기·갚기(납부·상환)",
                    "바꾸기(변경)", "만들기(가입·개설·신청)", "없애기(해지·해제·취소)"}   # 정보 질문이면 명사로만 잡힌 것을 뺀다
INFO_Q = re.compile(r"얼마|뭔가요|뭐예요|뭐에요|뭐죠|뭔지|무엇|무슨\s*뜻|뜻이|왜|이유|수수료|차이|어떤\s*경우|에\s*대해(서)?\s*(문의|궁금|여쭤|알고)|필요한가요")
WANT = re.compile(r"(?<!문의)(?<!질문)((할|하는)\s*수\s*있(나요|을까요|는지|어요)|하고\s*싶|싶어요|싶은데|싶습니다|싶어서|하려(고|구|는데|면)|해\s*주(세요|시|실)|할게요|할래요|원해|부탁)")
ASK_FORM = re.compile(r"\s*(나요|나\s*봐|는\s*(거|건|지)|ᆯ까|ㄹ까|까요|지요|죠)")      # '안 되 + 나요' 같은 묻는 꼴
NEED_Q = {"나요", "ᆫ가요", "ㄴ가요", "을까요", "ᆯ까요", "ㄹ까요", "는지", "나", "ᆸ니까", "습니까"}


def past_after(toks, j):
    """j번째 낱말(동사·동작 명사) 뒤가 과거형(-었-) 또는 관형형(-ㄴ/-은)인가. 명사면 뒤의 '하/되/받'을 건너뛴다."""
    k = j + 1
    if toks[j].tag in NOUN_TAGS and k < len(toks) and (toks[k].tag in ("XSV", "XSA") or (toks[k].form == "받" and toks[k].tag.startswith("VV"))):
        k += 1
    elif toks[j].tag in NOUN_TAGS:
        return False
    if k < len(toks):
        t = toks[k]
        if t.tag == "EP" and t.form in ("었", "았", "였", "ㅆ", "ᆻ"):
            return True
        if t.tag == "ETM" and t.form in ("ㄴ", "은", "ᆫ"):
            return True
    return False


def need_question(toks, j):
    """명사 + 하 + 어야 + 되/하 + 나요 (해야 되나요?) — 필요 여부를 묻는 것이지 원하는 동작이 아님"""
    k = j + 1
    if toks[j].tag in NOUN_TAGS and k < len(toks) and toks[k].tag == "XSV":
        k += 1
    if k < len(toks) and toks[k].tag == "EC" and toks[k].form in ("어야", "아야", "야"):
        for t in toks[k + 1:k + 4]:
            if t.tag == "EF":
                return t.form in NEED_Q
    return False


def _noun_ok(toks, j, base):
    nxt = toks[j + 1] if j + 1 < len(toks) else None
    if nxt is not None and nxt.tag in NOUN_TAGS and nxt.form not in HEAD_OK:
        return False                       # 명사가 다른 명사 앞에 붙어 꾸미면(이체+한도, 잔액+증명서) 동작이 아니다. 뒤 명사(머리)만 센다
    if base in NEED_VERB and not (nxt is not None and (nxt.tag in ("XSV", "XSA") or (nxt.form == "받" and nxt.tag.startswith("VV")))):
        return False
    if base in EXCLUDE_PREV and j > 0 and toks[j - 1].form in EXCLUDE_PREV[base]:
        return False
    return True


def _regex_hit(a, name, text):
    if a["regex"] is None:
        return False
    ms = list(a["regex"].finditer(text))
    if name == "안 될 때(오류·잠김)":
        ms = [m for m in ms if not ASK_FORM.match(text, m.end())]
    return bool(ms) and (a["context"] is None or bool(a["context"].search(text)))


def actions_of(text, toks):
    info = bool(INFO_Q.search(text)) and not WANT.search(text)
    found = []
    for name, a in ACTIONS.items():
        if a["anti"] is not None and a["anti"].search(text):
            continue
        noun_hit = verb_hit = False
        for j, t in enumerate(toks):
            base = t.form
            if t.tag in NOUN_TAGS and base in a["nouns"] and _noun_ok(toks, j, base):
                kind = "noun"
            elif t.tag.split("-")[0] in ("VV", "VA") and base in a["verbs"]:
                kind = "verb"
            else:
                continue
            if (a.get("past_ok") or not past_after(toks, j)) and not (not a.get("past_ok") and need_question(toks, j)):
                if kind == "noun":
                    noun_hit = True
                else:
                    verb_hit = True
                    break
        rx = _regex_hit(a, name, text)
        if a["soft"] is not None and a["soft"].search(text):
            noun_hit = True                     # 명사 hit 와 같게 취급 (정보 질문이면 빠짐)
        if info and name in NOT_WANT_ACTIONS and noun_hit and not (verb_hit or rx):
            noun_hit = False                    # 정보 질문의 주제일 뿐인 동작 명사
        if noun_hit or verb_hit or rx:
            found.append(name)
    return found or [ASK]
