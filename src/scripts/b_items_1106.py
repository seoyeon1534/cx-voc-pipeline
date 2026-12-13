"""금융 길잡이 '하려는 일' 목록과 은행 메뉴 연결 (2026-11-06). 결과: _메뉴/하려는일_연결표.csv, _트리테스트/tree_A.json, tree_B.json

- 기본: 소주제 하나 = 하려는 일 하나. 연결 메뉴는 menu_map_final_1106.py 의 연결표(subtopic_menu_map.csv) 그대로.
- 나누기 규칙: 소주제 안에서 고객 첫 두 발화에 두 동작이 각각 20% 이상 나오고(_동작/ 결과와 키워드 비율로 확인),
  동작마다 가는 은행 메뉴가 다를 때만 나눈다. 해당: 보험료 납부·자동이체(2), 해외송금·외화(34), 인증서(62).
  통장 분실(재발급 72% / 신고 4%)과 이체한도(확인 50% / 올리기 10%)는 원하는 일이 하나로 몰려 나누지 않는다.
- 메뉴 경로는 우리은행 전체메뉴 크롤링 원본(_메뉴/우리은행_전체메뉴_1106.txt)에 있는지 모두 확인한다.
- 트리 테스트 나무: A = 크롤링 원본 그대로 (이름 그대로 저장, 화면에서만 '(상세)'를 뺀다).
  B = 금융 길잡이: 첫 화면(급해요 + 대주제) → 하려는 일 (중주제는 누르는 칸이 아니라 묶음 제목).
"""
import json
import os

import pandas as pd

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
MENU_TXT = os.path.join(ROOT, "_메뉴", "우리은행_전체메뉴_1106.txt")
TT = os.path.join(ROOT, "_트리테스트")

SPLIT = {
    2: [("보험료 내기", "개인 > 보험 > 보험입금 > 계속/선납보험료 입금", "내기·갚기 67% (동작 사전 v2)"),
        ("보험료 자동이체 계좌·날짜 바꾸기", "개인 > 이체 > 자동이체 > 자동이체조회/등록/변경", "바꾸기 31% (동작 사전 v2)")],
    # 48: 동작 사전 v2 에서 새로 나온 단위 (2026-11-07). '인터넷으로 대출 상환 가능한가요'가 32% — 신청과 메뉴가 다르다.
    #     신청 결과 확인(보기 20%)은 신청내역조회로 신청 쪽 메뉴에 이미 있어 나누지 않는다.
    48: [("인터넷·모바일로 대출 신청", "개인 > 대출 > 인터넷대출신청 ; 개인 > 대출 > 인터넷대출실행 > 신청내역조회/대출실행", "만들기 28%, 신청 결과 보기 20%"),
         ("인터넷으로 대출 갚기", "개인 > 대출 > 원금상환/약정해지 > 원금상환/약정해지 ; 개인 > 대출 > 이자납입 > 이자(분할상환원리금) 조회/납부", "내기·갚기 32%")],
    34: [("외국으로 돈 보내기", "개인 > 외환/골드 > 해외송금 > 해외송금 ; 개인 > 외환/골드 > 해외송금 > 송금내역조회", "해외송금 45%"),
         ("외화 통장 만들기·외화로 바꾸기", "개인 > 외환/골드 > 외화예금 > 외화예금신규 ; 개인 > 외환/골드 > 인터넷환전 > 환전하기 ; 개인 > 외환/골드 > 국내외화이체 > 우리은행으로 이체", "외화예금·계좌 22%, 환전 8%")],
    62: [("인증서 새로 받기·갱신", "고객광장(상세) > 이용안내 > 공동인증서등록안내 > 공동인증서발급안내", "발급·갱신 61%"),
         ("다른 은행 인증서 등록·다른 기기로 옮기기", "고객광장(상세) > 이용안내 > 공동인증서등록안내 > 타기관공동인증서등록안내", "등록·옮기기 40%")],
}


def load_menu(path):
    root = {"name": "전체메뉴", "children": []}
    stack, paths = [root], set()
    for line in open(path, encoding="utf-8"):
        if line.startswith("# ") or not line.strip():
            continue
        if line.startswith("## "):
            node = {"name": line[3:].strip(), "children": []}
            root["children"].append(node)
            stack = [root, node]
            paths.add(node["name"])
            continue
        depth = (len(line) - len(line.lstrip(" "))) // 2
        node = {"name": line.strip(), "children": []}
        stack = stack[:depth + 2]
        stack[-1]["children"].append(node)
        stack.append(node)
        paths.add(" > ".join(n["name"] for n in stack[1:]))
    return root, paths


A, A_PATHS = load_menu(MENU_TXT)
V = pd.read_csv(os.path.join(ROOT, "_사건트리", "subtopic_v2.csv")).fillna("")
M = pd.read_csv(os.path.join(ROOT, "_메뉴", "subtopic_menu_map.csv")).fillna("").set_index("번호")

rows = []
for r in V.itertuples():
    base = {"대주제": r.대주제, "중주제": r.중주제, "소주제번호": r.번호, "소주제": r.소주제, "긴급": bool(r.긴급), "처리": r.처리,
            "상태": M.at[r.번호, "상태"] if r.번호 in M.index else ""}
    if r.번호 in SPLIT:
        for k, (name, paths, why) in enumerate(SPLIT[r.번호]):
            rows.append({**base, "B_ID": f"{r.번호}{'ab'[k]}", "하려는일": name, "메뉴경로": paths, "나눈근거": why})
    else:
        rows.append({**base, "B_ID": str(r.번호), "하려는일": r.소주제, "메뉴경로": M.at[r.번호, "메뉴경로"] if r.번호 in M.index else "", "나눈근거": ""})
B_ITEMS = pd.DataFrame(rows)
# 보이는 이름만 고침 (2026-11-09 사용자 결정): AI 페르소나 사전 점검에서 '안 찾아간 보험금' 과제를 길잡이로 15명 모두 못 찾음.
# 이름에 '보험금'이 없어서였다. 앱 메뉴('휴면예금 및 숨은 보험금 찾기')처럼 보험금을 이름에 넣는다. 소주제 이름(분석 키)은 그대로 둔다
NAME_FIX = {"15": "휴면 계좌·숨은 보험금 찾기"}
B_ITEMS["하려는일"] = [NAME_FIX.get(b, n) for b, n in zip(B_ITEMS["B_ID"], B_ITEMS["하려는일"])]
# 연결 확인 반영 (2026-11-07 사용자 확정): AI 페르소나 2명(상담사·앱 UX)이 따로 판정 → 상호 2차 검토한 합의본.
# ★ 연결 중 합의 '빼기'는 빼고, 추가 제안 중 둘 다 동의한 '추가'는 더한다. 끝까지 갈린 것은 사람1(A) 기준 (34b 맞음 유지, 18 추가 안 함).
REVIEW = os.path.join(ROOT, "_메뉴", "link_review_페르소나_합의.csv")
if os.path.exists(REVIEW):
    RV = pd.read_csv(REVIEW, dtype=str).fillna("")
    drop = set(map(tuple, RV.loc[(RV["구분"] == "★ 판정") & RV["합의"].str.startswith("빼기"), ["B_ID", "메뉴경로"]].values))
    add = RV.loc[(RV["구분"] == "추가 제안") & (RV["합의"] == "추가")].groupby("B_ID")["메뉴경로"].apply(list).to_dict()

    def _apply(b, ps):
        cur = [p.strip() for p in ps.split(";") if p.strip() and (b, p.strip()) not in drop]
        return " ; ".join(cur + [p for p in add.get(b, []) if p not in cur])
    _before = B_ITEMS["메뉴경로"].copy()
    B_ITEMS["메뉴경로"] = [_apply(b, ps) for b, ps in zip(B_ITEMS["B_ID"], B_ITEMS["메뉴경로"])]
    print("연결 확인 반영: 빼기", len(drop), "| 추가", sum(map(len, add.values())), "| 바뀐 하려는 일", int((_before != B_ITEMS["메뉴경로"]).sum()))
# 길잡이에 보일지 (2026-11-07 사용자 결정: 앱에서 안 되는 일은 넣지 않는다 — 지금은 완벽한 서비스보다 문제의식·구현법을 보여주는 것이 우선)
# '앱 메뉴 없음'(영업점·상담)과 '다른 기관'은 분석 기록에는 남기고 길잡이 화면(트리 B)에서는 뺀다
SHOW = {"바로 있음", "가까운 메뉴"}
B_ITEMS["길잡이표시"] = B_ITEMS["상태"].isin(SHOW)
B_SHOWN = B_ITEMS[B_ITEMS["길잡이표시"]]
from link_common_1106 import load_nodes  # noqa: E402  (연결 경로 확인은 우리은행 + 우리카드. 트리 A 는 우리은행만)
ALL_PATHS = {n["path"] for n in load_nodes()}
bad = [(b, p.strip()) for b, ps in zip(B_ITEMS["B_ID"], B_ITEMS["메뉴경로"]) for p in ps.split(";") if p.strip() and p.strip() not in ALL_PATHS]
assert not bad, f"크롤링 메뉴에 없는 경로: {bad}"
cols = ["B_ID", "대주제", "중주제", "소주제번호", "소주제", "하려는일", "긴급", "처리", "상태", "길잡이표시", "메뉴경로", "나눈근거"]
B_ITEMS[cols].to_csv(os.path.join(ROOT, "_메뉴", "하려는일_연결표.csv"), index=False, encoding="utf-8-sig")

# 트리 B: 첫 화면 = 급해요 + 대주제, 그 아래 = 중주제 묶음 제목 + 하려는 일
B = {"name": "금융 길잡이", "children": [{"name": "급해요", "children": [
    {"name": x.하려는일, "id": x.B_ID, "children": []} for x in B_SHOWN[B_SHOWN["긴급"]].itertuples()]}]}
for big in V["대주제"].unique():
    g = B_SHOWN[B_SHOWN["대주제"] == big]
    if g.empty:
        continue
    B["children"].append({"name": big, "children": [
        {"name": mid, "group": True, "children": [{"name": x.하려는일, "id": x.B_ID, "children": []} for x in g[g["중주제"] == mid].itertuples()]}
        for mid in g["중주제"].unique()]})
json.dump(A, open(os.path.join(TT, "tree_A.json"), "w", encoding="utf-8"), ensure_ascii=False)
json.dump(B, open(os.path.join(TT, "tree_B.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("하려는 일", len(B_ITEMS), "| 길잡이 표시", int(B_ITEMS["길잡이표시"].sum()), "| 소주제", B_ITEMS["소주제번호"].nunique(), "| 크롤링 메뉴 경로", len(A_PATHS), "| 상태",
      B_ITEMS["상태"].value_counts().to_dict())
