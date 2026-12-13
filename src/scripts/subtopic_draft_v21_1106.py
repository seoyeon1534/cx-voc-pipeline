"""소주제 초안 v2.1 — 은행 범위 (2026-11-06). 결과: _사건트리/subtopic_draft_v21.md, subtopic_v2.csv(v2.1로 갱신), dialog_subtopic.csv

v2(subtopic_draft_v2_1105.py, 2026-11-05)에 '일치율미달_정리안_1106.md'(사용자 승인 2026-11-06)를 반영했다.
  4) TOPIC_MOVE: 통합 토픽을 다른 소주제로 옮기거나 제외
  5) TOPIC_SPLIT: 한 통합 토픽 안을 고객 동작(action_lexicon.py)으로 나눠 일부 대화를 다른 소주제로 보낸다 → 배정이 대화 단위가 된다
  6) RENAME: 소주제 이름 바꾸기
  7) 판정 지표: '근거 없음'(카테고리 토픽이 어느 사건의 근거 토픽도 아님)을 뺀 비교 가능 일치율로 판정하고, 근거 없음 비율은 따로 적는다
소주제 집합(69개)과 번호는 v2와 같다. 대화 → 소주제 배정은 dialog_subtopic.csv 에 있고, 뒤 단계(동작 추출·메뉴 후보)는 이 파일을 쓴다.

---- 아래는 v2 설명 ----
소주제 초안 v2 — 은행 범위 (2026-11-05). 결과: _사건트리/subtopic_draft_v2.md, subtopic_v2.csv

초안 v1(subtopic_draft.md)의 소주제 정의는 그대로 쓰고, 근거(통합토픽 번호·대화 수·예시)는 노이즈 규칙 보완 후
다시 계산한 통합 토픽에서 자동으로 채운다. 사람(Claude)이 정한 것은 아래 세 가지뿐이고 모두 이 파일에 있다.
  1) BANK_GROUP: 은행 범위 축소 — 보험 소주제 42개를 8개로, 증권계좌는 증권사 연결로 (codebook_v4_설계.md 2장)
  2) CASE_EXTRA: v1에서 소주제로 만들지 않았던 기존 사건이 은행 범위에서 갈 곳
  3) TOPIC_MANUAL: 근거 토픽으로 연결되지 않은 통합 토픽의 배정 (고객 발화 예시를 읽고 정함)
연결 순서: 통합 토픽 → (근거토픽으로 연결된) 기존 사건 → v1 소주제 → v2 소주제. TOPIC_MANUAL 이 있으면 그것이 우선.
"""
import os
import re
from collections import defaultdict

import pandas as pd

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
TD = os.path.join(ROOT, "_사건트리")

# 1) 은행 범위: v1 소주제 번호 → v2 묶음 (대주제, 중주제, 이름, 처리)
INS_BANK, INS_LINK = "은행", "보험사 연결"
G = {
    "보험가입": ("보험", "가입 상담", "은행에서 보험 가입 상담", INS_BANK),
    "보험료": ("보험", "보험료", "보험료 납부·자동이체 변경", INS_BANK),
    "철회": ("보험", "가입 상담", "청약 철회", INS_BANK),
    "보험확인": ("보험", "내 보험 확인", "가입한 보험 확인", INS_BANK),
    "청구": ("보험", "보험사 연결", "보험금 청구 → 보험사 연결", INS_LINK),
    "보상": ("보험", "보험사 연결", "사고·피해 보상 → 보험사 연결", INS_LINK),
    "계약": ("보험", "보험사 연결", "계약 변경·증권·갱신·해지·환급 → 보험사 연결", INS_LINK),
    "약관대출": ("보험", "보험사 연결", "보험계약대출 → 보험사 연결", INS_LINK),
    "증권": ("투자·연금", "조회·세금", "증권계좌 잔고·주식 거래내역 → 증권사 연결", "증권사 연결"),
}
BANK_GROUP = {**{i: "보험가입" for i in range(1, 14)}, 14: "보험료", 21: "철회", 18: "보험확인",
              **{i: "청구" for i in list(range(24, 31)) + [103]}, **{i: "보상" for i in range(31, 41)},
              **{i: "계약" for i in (15, 16, 17, 19, 20, 22, 23)}, 41: "약관대출", 93: "증권"}
# 2) v1에서 소주제가 아니던 기존 사건
CASE_EXTRA = {"보험금 청구 방법·서류 문의": "G:청구", "보장 범위·보상 금액 문의": "G:청구",
              "금융·보험 용어 문의": "제외", "수술비 청구": "G:청구"}
# 3) 근거 토픽으로 연결되지 않은 통합 토픽 (값: 'G:묶음' 또는 v1 소주제 번호 또는 '제외'/'혼합')
TOPIC_MANUAL = {
    0: ("G:보상", "자동차 사고·보험 (가입 30%, 사고 접수·피해 보상·보장 확인 섞임) — 은행 범위에서는 보험사 연결"),
    2: ("G:청구", "도수치료·수술·입원·MRI 보험금 청구"),
    18: (68, "통장·보안카드 분실 재발급 (보안카드 일부 섞임)"),
    21: ("G:청구", "골절·넘어짐 보험금 청구"),
    22: (98, "비밀번호·인증서 로그인 오류 (4개 파일에 걸침)"),
    32: ("G:청구", "보험금 청구 방법·서류·지점 문의"),
    33: (51, "통장거래내역서·입출금거래내역서 발급"),
    59: ("G:보상", "산재 (업무 중 부상) — 보험사·근로복지공단"),
    68: ("G:청구", "아이 학교·놀이 중 다침 보상"),
    71: (50, "거래내역 확인 방법"),
    74: (47, "돌아가신 부모 통장 해지·금융거래내역 (상속)"),
    79: (57, "이체한도 감액·조정"),
    80: ("혼합", "가상계좌·이체 방법·자동이체가 섞임"),
    86: ("제외", "고객등급·완전판매 등 정보성 질문"),
    103: (102, "'엊그제 접속이 안 됐다' 시스템 접속 장애"),
    106: ("G:청구", "비염수술 보상 청구"),
    118: ("G:계약", "보험증권·약관 재발급"),
    125: (70, "체크카드 기능·발급"),
    128: (71, "신용카드 결제일 변경 (발급 질문 일부 섞임)"),
    129: (42, "모임통장·공동명의 통장 개설"),
    131: ("G:보상", "골프 홀인원·레저 보험 보상"),
}

# 4) 토픽 옮기기 (정리안 ②): 통합 토픽 → 소주제 이름 또는 '제외'
TOPIC_MOVE = {
    33: ("거래내역 조회 (개인·법인)", "'통장 거래내역 확인' 조회 대화 (거래내역서 발급에서 옮김)"),
    79: ("통장 잔액 조회 (자녀·가족 계좌 포함)", "'통장 잔고 확인' 대화 (이체한도에서 옮김)"),
    107: ("송금한 계좌·이체내역 확인", "'송금한 계좌번호 알고 싶다' 대화 (이체한도에서 옮김)"),
    35: ("연말정산·소득공제 증명", "연말정산 보험료·대출 소득공제 증명 (가입한 보험 확인에서 옮김)"),
    116: ("제외", "채권·금리·이자율 같은 금융 용어 질문 — 메뉴로 갈 일이 아님 (대출 내역에서 뺌)"),
    119: ("예금·적금 가입 (금리·우대·비과세·예금자보호)", "'인터넷으로 예금 가입' 대화 (인터넷뱅킹 가입·해지에서 옮김)"),
    # 2026-11-07 제안 A (사용자 수락): 토픽 37 은 ATM 낱말이 90건 중 21건뿐이고 대부분 '돈이 있는데 출금·이체가 안 됨'(장기 미사용·출금 제한·압류)
    37: ("막힌 계좌 풀기 (한도제한·장기 미사용·출금 제한)", "'잔고가 있는데 출금·이체가 안 돼요' 계좌 거래 제한 대화 (ATM 출금·입금이 안 될 때에서 옮김)"),
}
# 5) 토픽 안을 동작으로 나누기 (정리안 ③): 토픽 → (보낼 동작, 남길 동작, 보낼 소주제). 보낼 동작이 있고 남길 동작이 없는 대화만 보낸다
TOPIC_SPLIT = {
    24: ("보기(조회·확인)", "만들기(가입·개설·신청)", "펀드 잔고·수익률 조회"),
    34: ("만들기(가입·개설·신청)", "보내기(이체·송금)", "인터넷·모바일뱅킹 가입·해지"),
    0: ("만들기(가입·개설·신청)", "받기(청구·보상)", "은행에서 보험 가입 상담"),
}
# 5-2) 토픽 안을 낱말로 나누기: 토픽 → (정규식, 보낼 소주제). 정규식에 걸린 대화만 보낸다
#      토픽 75는 대출 증명서 대화(핵심 71%)에 '신용조회 기록·신용정보조회서' 질문이 섞여 있어, 신용 질문만 50으로 보낸다
TOPIC_SPLIT_KW = {75: (r"신용\s*(조회|등급|정보|점수|평점|기록)", "신용등급 확인·관리"),
                  # 2026-11-07 제안 D: 로그인 오류 토픽 22 안의 '인증서 유효기간 지남·갱신' → 인증서 소주제
                  22: (r"인증서.{0,15}(유효\s*기간|만료|갱신)|(유효\s*기간|만료|갱신).{0,15}인증서", "인증서 발급·갱신·다른 기기로 옮기기"),
                  # 2026-11-07 제안 B: 인터넷 대출 신청 토픽 29 에 섞인 지로·공과금 납부
                  29: (r"공과금|지로|지방세|국세(?!청)|재산세|자동차세|전기\s*요금|가스\s*요금", "공과금·지로·세금 내기")}
# 5-3) 소주제가 없는 대화(토픽 없음 등)를 낱말로 배정 (2026-11-07 제안 A·B·C). 자동 유사도 배정은 정확도가 낮아 하지 않고(_사건트리/토픽없음_및_배정오류_1107.md),
#      뜻이 분명한 낱말만 쓴다. 위에서부터 먼저 걸린 곳으로 간다. 이 대화들은 사람이 배정한 것으로 보고 일치율에서 뺀다.
KW_ASSIGN = [
    (r"공과금|지로|지방세|국세(?!청)|재산세|자동차세|전기\s*요금|가스\s*요금", "공과금·지로·세금 내기"),
    (r"장기\s*미사용|거래\s*제한|출금\s*제한|이체\s*제한|한도\s*제한", "막힌 계좌 풀기 (한도제한·장기 미사용·출금 제한)"),
    (r"압류", "대출·카드대금 연체·압류"),
    (r"개명|명의\s*변경|주소\s*변경|연락처\s*변경|전화\s*번호\s*변경|고객\s*정보\s*변경", "주소·연락처·명의 변경"),
    # 2026-11-07 토픽 없는 대화 표본(AI 페르소나 합의)에서 나온 새 일 2개 — 사용자 확인 후 넣음. '해외 사용 취소'는 막힌 카드 쪽이 먼저 받는다
    (r"카드.{0,20}(?:사용|결제|승인).{0,8}(?:안\s*돼|안\s*되|불가|거절)|카드.{0,10}(?:정지|차단|막혔|막혀)|해외\s*(?:사용|거래|결제).{0,10}(?:정지|차단|취소|설정)", "막힌 카드 풀기·해외 사용 설정"),
    (r"(?<!펀드)(?<!해외)(?:해외에서 거래한?|카드|결제|승인|매출|거래)\s?(?:한\s?)?(?:건을?\s?)?(?:내역\s?)?취소|취소(?:한|된|가 된)?\s?(?:결제|내역|금액|부분)|매출취소", "카드 결제 취소·환불 확인"),
]
# 5-4) 새 소주제 (v1 초안에 없던 것). 번호는 기존 번호를 바꾸지 않도록 맨 뒤(70~)에 붙인다
NEW_SUB = {"공과금·지로·세금 내기": ("예금·통장", "이체·출금", "우리은행 '개인 > 공과금' 메뉴가 있으나 소주제가 없었음. 토픽 없는 대화 46건 등 낱말로 배정 (2026-11-07 제안 B)"),
           # 71·72: 토픽 없는 대화 표본 100건 AI 페르소나 합의의 '새 일' 2건 (2026-11-07 사용자 확인)
           "카드 결제 취소·환불 확인": ("카드", "이용내역·결제", "토픽 없는 대화 표본의 새 일 (해외 승인취소 등). 소주제 없던 대화를 낱말로 배정 (2026-11-07)"),
           "막힌 카드 풀기·해외 사용 설정": ("카드", "분실·정지", "토픽 없는 대화 표본의 새 일 (해외결제 뒤 부정사용 의심 차단 등). 분실·도난과 다르다. 낱말로 배정 (2026-11-07)")}
# 6) 이름 바꾸기 (정리안 ①의 65)
RENAME = {"로그인·비밀번호 오류·잠김": "로그인·이체 오류·잠김",
          "한도제한계좌 해제": "막힌 계좌 풀기 (한도제한·장기 미사용·출금 제한)",       # 제안 A
          "명세서·우편물 수령지 변경": "주소·연락처·명의 변경"}                          # 제안 C

# ---------------------------------------------------------------- v1 초안 읽기
draft = open(os.path.join(TD, "subtopic_draft.md"), encoding="utf-8").read()
v1, big, mid = [], None, None
for line in draft.split("\n"):
    m = re.match(r"^## \d\. (\S+)", line)
    if m:
        big = m.group(1)
        continue
    if line.startswith("## "):
        big = None
    m = re.match(r"^\|([^|]*)\| (\d+) \|([^|]*)\|([^|]*)\|(.*)\|\s*$", line)
    if big and m:
        mid = m.group(1).strip() or mid
        v1.append({"id": int(m.group(2)), "big": big, "mid": mid, "name": m.group(3).replace("●", "").strip(),
                   "urgent": "●" in m.group(3), "decision": m.group(4).strip(), "evidence": m.group(5)})
cases = pd.read_csv(os.path.join(TD, "subtopic_candidates.csv")).fillna("")
case_names = cases[cases["구분"] == "기존사건"]["후보"].tolist()
# 기존 사건 → v1 소주제: ① 소주제 이름에 사건 이름이 들어 있으면 그 행 ② 아니면 근거 칸에서 사건 이름이 가장 앞에 나오는 행
# (근거 칸 뒤쪽의 '…[사고] 39% 섞임' 같은 언급보다 앞쪽의 주 근거를 우선한다)
norm = lambda s: re.sub(r"[\s()·]", "", s)
case2v1 = {}
for name in case_names:
    by_name = [r for r in v1 if norm(name) in norm(r["name"]) or norm(r["name"]) in norm(name)]
    if by_name:
        case2v1[name] = by_name[0]["id"]
        continue
    hits = [(r["evidence"].find(name), r["id"]) for r in v1 if name in r["evidence"]]
    if hits:
        case2v1[name] = min(hits)[1]

# ---------------------------------------------------------------- v2 소주제 만들기
v2 = {}      # key → dict
order = []


def key_of_v1(i):
    return "G:" + BANK_GROUP[i] if i in BANK_GROUP else f"V:{i}"


for r in v1:
    k = key_of_v1(r["id"])
    if k not in v2:
        if k.startswith("G:"):
            b, md, nm, how = G[k[2:]]
            v2[k] = {"big": b, "mid": md, "name": nm, "처리": how, "urgent": False, "v1": [], "cases": [], "topics": {}, "note": []}
        else:
            v2[k] = {"big": r["big"], "mid": r["mid"], "name": r["name"], "처리": "은행", "urgent": r["urgent"],
                     "v1": [], "cases": [], "topics": {}, "note": [r["decision"]]}
        order.append(k)
    v2[k]["v1"].append(r["id"])
for k in order:
    v2[k]["name"] = RENAME.get(v2[k]["name"], v2[k]["name"])
for nm, (b, md, why) in NEW_SUB.items():
    v2["N:" + nm] = {"big": b, "mid": md, "name": nm, "처리": "은행", "urgent": False, "v1": [], "cases": [], "topics": {}, "note": [why]}
    order.append("N:" + nm)
for name in case_names:
    if name in CASE_EXTRA:
        tgt = CASE_EXTRA[name]
        if tgt.startswith("G:"):
            v2[tgt]["cases"].append(name)
    elif name in case2v1:
        v2[key_of_v1(case2v1[name])]["cases"].append(name)

links = pd.read_csv(os.path.join(TD, "topic_case_links.csv")).fillna("")
unassigned = []
for t in links.itertuples():
    if t.ptopic in TOPIC_MANUAL:
        tgt, why = TOPIC_MANUAL[t.ptopic]
        if tgt in ("혼합", "제외"):
            unassigned.append((t.ptopic, t.n_dialogs, tgt, why))
            continue
        k = tgt if isinstance(tgt, str) else key_of_v1(tgt)
        v2[k]["topics"][t.ptopic] = (t.n_dialogs, "직접 배정", t.examples.split(" | ")[0])
        continue
    case = t.연결사건 if t.연결방법 == "근거토픽" else ""
    k = None
    if case in CASE_EXTRA and CASE_EXTRA[case].startswith("G:"):
        k = CASE_EXTRA[case]
    elif case in case2v1:
        k = key_of_v1(case2v1[case])
    if k:
        v2[k]["topics"][t.ptopic] = (t.n_dialogs, case, t.examples.split(" | ")[0])
    else:
        unassigned.append((t.ptopic, t.n_dialogs, "미배정", f"{t.연결방법}:{t.연결사건} | {', '.join(t.top_words.split(', ')[:5])}"))

name2key = {v2[k]["name"]: k for k in order}
for t, (tgt, why) in TOPIC_MOVE.items():
    n_ex = None
    for k in order:
        if t in v2[k]["topics"]:
            n_ex = v2[k]["topics"].pop(t)
    unassigned[:] = [u for u in unassigned if u[0] != t]
    row = links[links["ptopic"] == t].iloc[0]
    if tgt == "제외":
        unassigned.append((t, int(row.n_dialogs), "제외", why))
    else:
        v2[name2key[tgt]]["topics"][t] = (int(row.n_dialogs), "옮김", row.examples.split(" | ")[0])
        v2[name2key[tgt]]["note"].append(f"토픽 {t}: {why}.")

# 통합 토픽 근거가 없는 소주제: 첫 두 고객 발화(앞말 정제 후) 키워드로 센 대화 수를 함께 적는다 (유지 판단용, 대략값)
KEYWORD = {"청약 철회": r"철회", "휴면·장기미사용 계좌 찾기·정리": r"휴면|장기 ?미사용",
           "막힌 계좌 풀기 (한도제한·장기 미사용·출금 제한)": r"한도제한|한도 ?하향|하향|장기 ?미사용|거래 ?제한|출금 ?제한|이체 ?제한",
           "공과금·지로·세금 내기": r"공과금|지로|지방세|국세(?!청)|재산세|자동차세|전기 ?요금|가스 ?요금",
           "카드 결제 취소·환불 확인": r"(?<!펀드)(?<!해외)(?:해외에서 거래한?|카드|결제|승인|매출|거래)\s?(?:한\s?)?(?:건을?\s?)?(?:내역\s?)?취소|취소(?:한|된|가 된)?\s?(?:결제|내역|금액|부분)|매출취소",
           "막힌 카드 풀기·해외 사용 설정": r"카드.{0,20}(?:사용|결제|승인).{0,8}(?:안\s*돼|안\s*되|불가|거절)|카드.{0,10}(?:정지|차단|막혔|막혀)|해외\s*(?:사용|거래|결제).{0,10}(?:정지|차단|취소|설정)",
           "보이스피싱·금융사기": r"보이스피싱|스미싱|사기", "카드 포인트·선불카드·상품권": r"포인트|캐시백|선불카드|상품권",
           "신용등급 확인·관리": r"신용등급|신용점수|신용 ?평점", "대출·카드대금 연체·압류": r"(?:대출|카드|이자|원금).{0,12}(?:연체|미납)|(?:연체|미납).{0,12}(?:대출|카드|이자)|압류",
           "퇴직연금(IRP·DC·DB) 가입·이전": r"퇴직연금|IRP|DC형|DB형", "펀드 해지·환매": r"펀드.{0,8}(?:해지|환매)|환매",
           "퇴직연금·보험 중도인출": r"중도인출", "펀드 잔고·수익률 조회": r"펀드.{0,8}(?:잔고|수익률|조회)|수익률",
           "연말정산·소득공제 증명": r"연말정산|소득공제|세액공제", "OTP·보안카드 발급·등록": r"OTP.{0,8}(?:발급|등록|신청)|보안카드.{0,6}(?:발급|신청)",
           "보안카드·OTP 분실": r"(?:보안카드|OTP).{0,10}(?:분실|잃어)"}
first2 = pd.concat([pd.read_csv(os.path.join(ROOT, c, "dialogs.csv"), dtype=str, usecols=["first2_customer"])
                    for c in ["사고_및_보상_문의", "상품_가입_및_해지", "이체출금대출서비스", "잔고_및_거래내역"]])["first2_customer"].fillna("")
kw_count = {k: int(first2.str.contains(p).sum()) for k, p in KEYWORD.items()}

# ---------------------------------------------------------------- 대표 예시와 사건 일치율
# 대표 예시: 소주제에 배정된 통합 토픽의 대화 중 '그 소주제에 묶인 기존 사건의 근거 토픽'에 속한 대화(핵심 대화)만 후보로 삼고,
# 핵심 대화의 임베딩 중심에 가장 가까운 대화 3개를 고른다 (첫 두 고객 발화, 앞말 정제 후).
# 사건 일치율: 배정된 대화 중 핵심 대화 비율. 낮으면 배정된 토픽에 다른 상황이 많이 섞였다는 뜻이다.
import json
import numpy as np
CATS = ["사고_및_보상_문의", "상품_가입_및_해지", "이체출금대출서비스", "잔고_및_거래내역"]
pdlg = pd.read_csv(os.path.join(TD, "pooled_dialogs.csv"), dtype=str).fillna("")
cat_order = list(dict.fromkeys(pdlg["category"]))
EMB = np.vstack([np.load(os.path.join(ROOT, c, "embeddings.npy")) for c in cat_order]).astype(np.float32)
assert len(EMB) == len(pdlg)
txt = pd.concat([pd.read_csv(os.path.join(ROOT, c, "dialogs.csv"), dtype=str, usecols=["dialog_id", "first2_customer"]).assign(category=c)
                 for c in CATS]).fillna("")
pdlg = pdlg.merge(txt, on=["category", "dialog_id"], how="left")
owner = {}
for c in CATS:
    cb = json.load(open(os.path.join(ROOT, c, "codebook.json"), encoding="utf-8"))
    for name, ts in cb.get("사건_근거토픽", {}).items():
        for t in ts:
            owner[(c, str(t))] = name
pdlg["case"] = [owner.get((c, t), "") for c, t in zip(pdlg["category"], pdlg["topic"])]


def representatives(idx, k=3):
    idx = [i for i in idx if pdlg.at[i, "dup_rep"] == "1" and pdlg.at[i, "first2_customer"]] or list(idx)
    if not idx:
        return []
    c = EMB[idx].mean(axis=0)
    order_ = np.array(idx)[np.argsort(-(EMB[idx] @ c))]
    return list(dict.fromkeys(pdlg.loc[order_, "first2_customer"].str.slice(0, 70)))[:k]


# 대화 단위 배정: 토픽 → 소주제, 그다음 TOPIC_SPLIT 으로 일부 대화를 옮긴다
import sys
sys.path.insert(0, r"C:\Users\USER\.claude\skills\callcenter-voc\scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import strip_preamble  # noqa: E402
from action_lexicon import actions_of  # noqa: E402
from kiwipiepy import Kiwi  # noqa: E402
t2key = {t: k for k in order for t in v2[k]["topics"]}
pdlg["pt"] = pdlg["ptopic"].astype(int)
pdlg["key"] = pdlg["pt"].map(t2key)
kiwi = Kiwi()
split_log = []
moved_dialogs = set()   # 사람이 옮긴 대화 (동작·낱말로 나눔)
for t, (go, stay, tgt) in TOPIC_SPLIT.items():
    idx = pdlg.index[pdlg["pt"] == t]
    texts = [strip_preamble(x)[0] for x in pdlg.loc[idx, "first2_customer"]]
    acts = [actions_of(x, tk) for x, tk in zip(texts, kiwi.tokenize(texts))]
    move = [i for i, a in zip(idx, acts) if go in a and stay not in a]
    pdlg.loc[move, "key"] = name2key[tgt]
    split_log.append((t, len(idx), len(move), go, tgt))
    v2[name2key[tgt]]["note"].append(f"토픽 {t}의 '{go}' 대화 {len(move)}건을 받음 (동작으로 나눔).")
    moved_dialogs.update(move)
for t, (pat, tgt) in TOPIC_SPLIT_KW.items():
    idx = pdlg.index[pdlg["pt"] == t]
    move = [i for i in idx if re.search(pat, pdlg.at[i, "first2_customer"])]
    pdlg.loc[move, "key"] = name2key[tgt]
    split_log.append((t, len(idx), len(move), pat, tgt))
    v2[name2key[tgt]]["note"].append(f"토픽 {t}에서 '{pat[:20]}…' 낱말이 든 대화 {len(move)}건을 받음 (낱말로 나눔).")
    moved_dialogs.update(move)
kw_log = []
first2_strip = pdlg["first2_customer"].map(lambda x: strip_preamble(x)[0] if isinstance(x, str) else "")
for pat, tgt in KW_ASSIGN:
    move = [i for i in pdlg.index[pdlg["key"].isna()] if re.search(pat, first2_strip.at[i])]
    pdlg.loc[move, "key"] = name2key[tgt]
    kw_log.append((pat, tgt, len(move)))
    v2[name2key[tgt]]["note"].append(f"소주제 없던 대화 {len(move)}건을 낱말로 받음.")
    moved_dialogs.update(move)
for k in order:
    s = v2[k]
    in_topics = pdlg.index[pdlg["key"] == k]
    s["n"] = len(in_topics)
    s["topic_n"] = pdlg.loc[in_topics, "pt"].value_counts().to_dict()
    core = [i for i in in_topics if pdlg.at[i, "case"] in s["cases"]] if s["cases"] else list(in_topics)
    manual_t = {t for t, v in s["topics"].items() if v[1] in ("직접 배정", "옮김")}
    human = {i for i in in_topics if pdlg.at[i, "pt"] in manual_t or i in moved_dialogs}
    auto = [i for i in in_topics if i not in human]            # 근거 토픽 경로로 배정된 대화
    core = [i for i in auto if pdlg.at[i, "case"] in s["cases"]] if s["cases"] else list(auto)
    none_ = [i for i in auto if pdlg.at[i, "case"] == ""]
    ok = len(auto) and s["cases"]
    s["사람배정"] = round(len(human) / len(in_topics), 2) if len(in_topics) else None
    s["일치율"] = round(len(core) / len(auto), 2) if ok else None
    s["근거없음"] = round(len(none_) / len(auto), 2) if ok else None
    comp = len(auto) - len(none_)
    s["비교가능일치율"] = round(len(core) / comp, 2) if ok and comp else None
    core = core or list(in_topics)
    if len(in_topics):
        s["examples"] = representatives(core or list(in_topics))
    elif s["name"] in KEYWORD:
        hit = pdlg.index[pdlg["first2_customer"].str.contains(KEYWORD[s["name"]])]
        s["examples"] = representatives(list(hit))
    else:
        s["examples"] = []

# ---------------------------------------------------------------- 출력
BIG_ORDER =["보험", "예금·통장", "카드", "대출", "투자·연금", "전자금융·인증"]
rows = []
for k in order:
    s = v2[k]
    n = s["n"]
    full = {t: v[0] for t, v in s["topics"].items()}
    top = sorted(s["topic_n"].items(), key=lambda kv: -kv[1])
    rows.append({"key": k, "대주제": s["big"], "중주제": s["mid"], "소주제": s["name"], "처리": s["처리"], "긴급": s["urgent"],
                 "v1번호": ",".join(map(str, s["v1"])), "기존사건": " / ".join(s["cases"]),
                 "통합토픽": ", ".join(f"{t}{'' if s['topic_n'][t] == full.get(t, -1) else '*'}({c})" for t, c in top), "대화수": n,
                 "사건일치율": s["일치율"], "사람배정비율": s["사람배정"], "근거없음비율": s["근거없음"], "비교가능일치율": s["비교가능일치율"], "예시": " | ".join(s["examples"]), "메모": " ".join(x for x in s["note"] if x)})
V = pd.DataFrame(rows)
# 사건 일치율 판정 (2026-11-06, 사용자 결정: 검토 기준 70%). 근거: Lombard et al.(2002) .80 대부분 허용 / .70 탐색 연구 하한,
# McHugh(2012) 단순 일치율 80% 최소 권고. 우리 지표는 순도 성격이라 고정 합격선은 없고 걸러 보기용이다.
FIT_PASS, FIT_OK, FIT_LOW = 0.8, 0.7, 0.5
def fit_grade(x):
    if pd.isna(x):
        return "비교 불가"
    return "통과" if x >= FIT_PASS else "용인" if x >= FIT_OK else "검토" if x >= FIT_LOW else "재배정"
V["일치판정"] = V["비교가능일치율"].map(fit_grade)  # v2.1: 근거 없음을 뺀 비교 가능 일치율로 판정
V["근거부족"] = V["근거없음비율"].map(lambda x: bool(pd.notna(x) and x >= 0.5))
V["_b"] = V["대주제"].map(BIG_ORDER.index)
is_new = V["key"].str.startswith("N:")
V = pd.concat([V[~is_new].sort_values(["_b"], kind="stable"), V[is_new]]).drop(columns="_b").reset_index(drop=True)
V.insert(0, "번호", range(1, len(V) + 1))           # 새 소주제는 맨 뒤 → 기존 번호 1~69 는 그대로
V.to_csv(os.path.join(TD, "subtopic_v2.csv"), index=False, encoding="utf-8-sig")
key2no = dict(zip(V["key"], V["번호"]))
pdlg.loc[pdlg["key"].notna(), ["category", "dialog_id", "ptopic"]].assign(번호=pdlg.loc[pdlg["key"].notna(), "key"].map(key2no).astype(int)) \
    .to_csv(os.path.join(TD, "dialog_subtopic.csv"), index=False, encoding="utf-8-sig")

L = ["# 소주제 초안 v2.1 — 은행 범위 (2026-11-06)", "",
     "은행 앱 안 원스톱 센터 기준으로 줄인 초안이다. **사람 검토 전까지 초안이다.** 만든 방법과 사람이 정한 배정은 "
     "`_scripts/subtopic_draft_v21_1106.py`에 모두 있고, 근거(통합토픽·대화 수·예시)는 노이즈 규칙 보완 후 다시 계산한 결과에서 자동으로 채웠다.", "",
     f"- 소주제 {len(V)}개 (v1 103개). 처리: " + ", ".join(f"{k} {v}" for k, v in V["처리"].value_counts().items()),
     f"- 통합 토픽 {len(links)}개 중 소주제에 배정 {len(links) - len(unassigned)}개, 배정 안 함 {len(unassigned)}개 (아래 표)",
     "- v2.1 변경 (일치율미달_정리안_1106.md, 사용자 승인): 토픽 옮기기 7건, 토픽 안을 동작으로 나누기 3건, 이름 바꾸기 1건, 판정 지표 변경.",
     "- 대화 수는 그 소주제에 배정된 대화 수다 (토픽 없음 35%는 빠짐). 통합토픽 옆 *는 그 토픽의 일부 대화만 배정된 것(동작으로 나눔).",
     "- 사건 일치율(비교 가능): 배정된 대화 중 카테고리 토픽이 어느 사건의 근거 토픽도 아닌 대화('근거 없음')를 빼고, 그 소주제 사건의 근거 토픽에 속한 대화 비율. 판정: 80% 이상 통과, 70~80% 용인, 50~70% 검토(⚠), 50% 미만 재배정(⚠⚠). 70% 기준은 내용분석 일치도의 탐색 연구 하한(Lombard 외 2002)을 빌렸다. 근거 없음 비율 50% 이상은 '근거부족'(†)으로 따로 표시한다. 사람이 배정한 대화(직접 배정·옮김·나눔)는 일치율 계산에서 뺀다 — 사람 판단을 근거 토픽과 비교할 수는 없어서다.",
     "- 대표 예시: 그 소주제 사건에 속한 대화 중 임베딩 중심에 가장 가까운 대화 (첫 두 고객 발화, 앞말 정제 후). 근거 토픽이 없으면 키워드로 찾은 대화에서 고른다.",
     "- v1 번호: 초안 v1(`subtopic_draft.md`)의 소주제 번호. 보험은 여러 개를 묶었다.", ""]
for b in BIG_ORDER:
    g = V[V["대주제"] == b]
    L += [f"## {b} (소주제 {len(g)})", "", "| 번호 | 중주제 | 소주제 | 처리 | 대화 | 일치율(비교 가능) | 근거 없음 | 통합토픽 | 기존 사건 | v1 | 대표 예시 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        ev = r.통합토픽 or (f"없음 ⚠ (키워드 {kw_count[r.소주제]}건)" if r.소주제 in kw_count else "없음 ⚠")
        fit = "" if pd.isna(r.비교가능일치율) else (f"{r.비교가능일치율:.0%}" + {"검토": " ⚠", "재배정": " ⚠⚠"}.get(r.일치판정, ""))
        nn = "" if pd.isna(r.근거없음비율) else f"{r.근거없음비율:.0%}" + (" †" if r.근거부족 else "")
        ex = " / ".join(f"“{e[:45]}”" for e in r.예시.split(" | ")[:2] if e)
        L.append(f"| {r.번호} | {r.중주제} | {'● ' if r.긴급 else ''}{r.소주제} | {r.처리} | {r.대화수} | {fit} | {nn} | {ev} | {r.기존사건} | {r.v1번호} | {ex} |")
    L.append("")
L += ["## 소주제에 배정하지 않은 통합 토픽", "", "| 통합토픽 | 대화 | 판단 | 이유·내용 |", "|---|---|---|---|"]
for t, n, how, why in sorted(unassigned, key=lambda x: -x[1]):
    L.append(f"| {t} | {n} | {how} | {why} |")
L += ["", "## 검토할 점", "",
      "1. 보험을 8개로 묶은 것이 맞는지 (`codebook_v4_설계.md` 2장). 특히 '가입한 보험 확인'을 은행 처리로 둔 것.",
      "2. 통합토픽이 '없음 ⚠'인 소주제: 통합 토픽으로는 다른 소주제에 흡수됐다. 괄호 안 키워드 건수(첫 두 고객 발화 기준, 대략값)를 보고 유지할지 합칠지 정한다. "
      "은행 센터에 꼭 필요한 일(펀드 해지, 보이스피싱 등)은 건수가 적어도 유지를 권한다.",
      "3. 배정하지 않은 통합 토픽 중 '미배정'이 있으면 어느 소주제로 갈지.",
      "4. 상속(돌아가신 가족의 계좌 정리)과 미성년 자녀를 별도 소주제로 둘지 (v1 검토 점 그대로).",
      f"5. 사건 일치율 70% 미만 {int(V['일치판정'].isin(['검토', '재배정']).sum())}개 (⚠ 검토 / ⚠⚠ 재배정): 대표 예시와 배정 토픽을 보고 다른 상황이 섞였는지, 토픽을 옮기거나 소주제를 나눌지 정한다."]
open(os.path.join(TD, "subtopic_draft_v21.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("일치판정", V["일치판정"].value_counts().to_dict(), "| 근거부족", int(V["근거부족"].sum()))
print("동작으로 나눔", split_log)
print("v2 소주제", len(V), V["처리"].value_counts().to_dict(), "배정 안 함", len(unassigned),
      "근거 없음", int((V["통합토픽"] == "").sum()), [u for u in unassigned if u[2] == "미배정"])
