"""실전형 트리 테스트 v2 — 신한 슈퍼SOL 앱 기준 (2026-11-09).
결과: _트리테스트/v2_앱/ 아래 tree_A_app.json, tree_B_app.json, tasks_v2_app.csv/.md, 과제_배정_v2_app.csv, 트리테스트_v2_앱.html

무엇을 비교하나
- A 앱 전체메뉴: 신한 슈퍼SOL 앱 전체메뉴 그대로 (탭 7개 → 회색 소제목 묶음 → 메뉴 310개). 사용자가 녹화한 안쪽 화면이 있는 17개 메뉴는
  한 단계 더 들어간다 (app_inner_1109.INNER). 나머지 메뉴는 끝 항목이다.
- B 금융 길잡이 (앱판): 급해요 + 대주제 6개 → 중주제 묶음 → 하려는 일 (프로토타입 v3 앱판과 같은 70개).
과제 고르는 규칙 (v1 규칙 그대로, tree_tasks_1106.py 설명 참고)
- 원문은 떼어 둔 대화(holdout)의 첫 고객 발화. 과제문은 상황과 동작만 살려 고쳐 쓰고, 메뉴 이름을 옮기지 않는다.
- v2는 '정답 화면을 사용자가 앱에서 실제로 보고 찍은' 일만 과제로 쓴다 (스크린샷·영상으로 기능을 확인한 메뉴). 그래서 은행 탭 일이 대부분이다.
- v1 과제 중 조건에 맞는 12개는 과제문을 그대로 쓰고(원 ID를 남김), 6개는 떼어 둔 대화에서 새로 골랐다.
정답 (Claude 초안, 두 사람이 확인할 것)
- A 정답: 앱 나무의 끝 항목 경로. 여러 개 허용. '… > *' = 그 메뉴 안 아무 항목.
- B 정답: 과제 뜻에 맞는 하려는 일(B_ID). 채점 때는 고른 하려는 일의 앱 연결(3단계, 없으면 입구)이 A 정답에 닿는지도 따로 본다.
"""
import json
import os
import re
import sys

import pandas as pd

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
sys.path.insert(0, os.path.join(ROOT, "_scripts"))
from app_inner_1109 import INNER, SCREEN_IS_FUNCTION, link3  # noqa: E402
from app_menu_1107 import APP_ONLY, app_link, load_app  # noqa: E402

OUT = os.path.join(ROOT, "_트리테스트", "v2_앱")
os.makedirs(os.path.join(OUT, "결과"), exist_ok=True)
VERSION = "v2-app-20261109c"  # c: 정답 확인 반영 (A11 과제문, A12·A14 정답 추가) + 55 연결 변경  # b: 일 15 이름 바꿈 + 보험 분야에도 보이게 (AI 페르소나 사전 점검 뒤)
BK = "은행"

# ---------------------------------------------------------------- 나무 A: 앱 전체메뉴 (+ 녹화한 안쪽 화면)
ROWS = load_app()


def inner_children(key):
    out, cur = [], None
    for g, it in INNER[key]:
        leaf = {"name": it, "children": []}
        if not g:
            out.append(leaf)
            cur = None
        elif cur is not None and cur["name"] == g:
            cur["children"].append(leaf)
        else:
            cur = {"name": g, "group": True, "children": [leaf]}
            out.append(cur)
    return out


A = {"name": "신한 슈퍼SOL 전체메뉴", "children": []}
for tab in dict.fromkeys(t for t, _, _ in ROWS):
    groups = {}
    for t, g, i in ROWS:
        if t == tab:
            groups.setdefault(g, []).append({"name": i, "children": inner_children((t, g, i)) if (t, g, i) in INNER else []})
    A["children"].append({"name": tab, "children": [{"name": g, "group": True, "children": it} for g, it in groups.items()]})


def leaves(node, path=()):
    if node.get("group"):
        for c in node["children"]:
            yield from leaves(c, path)
        return
    p = path + (node["name"],) if path is not None else ()
    if not node["children"]:
        yield " > ".join(p)
    for c in node["children"]:
        yield from leaves(c, p)


A_LEAVES = set()
for tab in A["children"]:
    A_LEAVES |= set(leaves(tab))
assert len([x for x in A_LEAVES if x.count(" > ") == 1]) + len(INNER) == len(ROWS), "메뉴 수 확인"


def tp(path):
    """'탭 > 분류 > 메뉴 [> 항목]' → 나무 경로 '탭 > 메뉴 [> 항목]' (회색 소제목·분류는 화면 제목일 뿐 누르는 단계가 아니라 경로에 없다)"""
    seg = path.split(" > ")
    return " > ".join(seg[:1] + seg[2:])

# ---------------------------------------------------------------- 나무 B: 길잡이 앱판
BI = pd.read_csv(os.path.join(ROOT, "_메뉴", "하려는일_연결표.csv"), dtype=str).fillna("")
AL = app_link()
APP_SHOW = {b for b in APP_ONLY if AL.get(b)}
BS = BI[(BI["길잡이표시"] == "True") | BI["B_ID"].isin(APP_SHOW)].copy()
BS["하려는일"] = [re.sub(r"\s*→\s*\S+ 연결$", "", n) if b in APP_SHOW else n for b, n in zip(BS["B_ID"], BS["하려는일"])]
TB = {"name": "금융 길잡이", "children": [{"name": "급해요", "children": [
    {"name": x.하려는일, "id": x.B_ID, "children": []} for x in BS[BS["긴급"] == "True"].itertuples()]}]}
for big in BS["대주제"].unique():
    g = BS[BS["대주제"] == big]
    TB["children"].append({"name": big, "children": [
        {"name": mid, "group": True, "children": [{"name": x.하려는일, "id": x.B_ID, "children": []} for x in g[g["중주제"] == mid].itertuples()]}
        for mid in g["중주제"].unique()]})

# 다른 분야에도 같이 보이는 일 (prototype_build_1107.ALSO 와 같게): 15 → 보험 > 내 보험 확인
ALSO = {"15": ("보험", "내 보험 확인")}
for b_, (big_, mid_) in ALSO.items():
    x = BS[BS["B_ID"] == b_].iloc[0]
    for top in TB["children"]:
        if top["name"] == big_:
            for grp in top["children"]:
                if grp.get("group") and grp["name"] == mid_:
                    grp["children"].append({"name": x["하려는일"], "id": b_, "children": []})

# ---------------------------------------------------------------- 과제
# (과제ID, v1 과제ID 또는 "", 원 대화(카테고리, ID), 과제문, A 정답 경로들, B 정답 B_ID들)
P = lambda *x: " > ".join(x)  # noqa: E731
TASKS = [
    ("A01", "T07", None, None, [P(BK, "조회/관리", "전체계좌 조회")], ["16"]),
    ("A02", "T08", None, None, [P(BK, "조회/관리", "입출금 거래내역")], ["17"]),
    ("A03", "T10", None, None, [P(BK, "모바일창구", "증명서 발급", "예금잔액증명서")], ["19"]),
    ("A04", "T14", None, None, [P(BK, "이체", "이체관리", "이체한도 관리")], ["24"]),
    ("A05", "T16", None, None, [P(BK, "이체", "간편앱출금")], ["27"]),
    ("A06", "T18", None, None, [P(BK, "이체", "이체결과 조회")], ["30", "21"]),
    ("A07", "T19", None, None, [P("고객센터", "고객센터", "이용안내"), P(BK, "상품관리", "입출금", "수수료우대정보")], ["31"]),
    ("A08", "T20", None, None, [P(BK, "이체", "자동이체", "관리"), P(BK, "이체", "자동이체", "조회"),
                                P(BK, "세금/공과금", "자동납부", "정기납부 조회/해지"), P(BK, "세금/공과금", "자동납부", "정기납부 조회/해지 ")], ["32"]),
    ("A09", "T32", None, None, [P(BK, "자산관리", "금리인하요구권 대행 서비스")], ["49"]),
    ("A10", "T34", None, None, [P(BK, "상품관리", "펀드", "실질투자수익률 보고서"), P(BK, "상품관리", "펀드", "펀드리포트")], ["59"]),
    # 정답 확인 (2026-11-09, 사람 2명 대신 사용자 결정: AI 페르소나 사전 점검에서 나온 후보 반영)
    #   A11: '방법을 모릅니다'가 애매해서 10/15가 그냥 계좌이체를 고름 → 방법을 알려 주는 곳을 찾는다는 뜻이 드러나게 고침
    #   A12: 증권 › 자녀 계좌 만들기 추가 (자녀 명의 펀드는 증권 계좌로도 됨) / A14: 보험 › 휴면보험금 신청 추가 (보험 탭의 같은 기능)
    ("A11", "T37", None, "처음이라 인터넷뱅킹으로 돈 보내는 방법을 차근차근 알려 주는 곳을 찾고 싶습니다.", [P(BK, "신한 슈퍼SOL 사용팁", "신한 슈퍼SOL 사용팁", "계좌이체"),
                                P(BK, "신한 슈퍼SOL 사용팁", "신한 슈퍼SOL 사용팁", "쏠편한 이체")], ["67"]),
    ("A12", "S01", None, None, [P(BK, "특화라운지", "리틀 신한 케어", "아이 상품 추천 서비스"),
                                P(BK, "특화라운지", "리틀 신한 케어", "우리아이 통장 만들기"), P("증권", "계좌개설", "자녀 계좌 만들기")], ["12"]),
    ("A13", "", ("상품_가입_및_해지", "A16843"), "평소 돈을 넣고 빼던 통장을 없애고 싶습니다.",
     [P(BK, "상품관리", "입출금", "계좌 해지")], ["13"]),
    ("A14", "", ("사고_및_보상_문의", "A30170"), "예전에 들었던 보험에서 받을 돈이 남았는데 안 찾아간 게 있는지 알아보고 싶습니다.",
     [P(BK, "조회/관리", "휴면예금 및 숨은 보험금 찾기"), P("보험", "지급금신청/조회", "휴면보험금 신청")], ["15"]),
    ("A15", "", (None, "A17073"), "한국 돈을 미국 달러로 바꾸고 싶습니다.", [P(BK, "외환", "환전", "환전하기")], ["34b"]),
    ("A16", "", (None, "A31208"), "중국에 있는 사람에게 돈을 보내고 싶습니다.",
     [P(BK, "외환", "해외송금", x) for x in ["신한 쏠빠른 해외송금", "쏠편한 해외송금", "신한 Wise 해외송금", "비교하고 보내기"]], ["34a"]),
    ("A17", "", (None, "A19051"), "회사에 소득공제 서류로 낼, 내가 넣은 돈을 확인해 주는 서류를 받고 싶습니다.",
     [P(BK, "모바일창구", "증명서 발급", x) for x in ["청약납입증명서", "펀드납입증명서", "원천징수영수증"]] + [P(BK, "자산관리", "연말정산")], ["61"]),
    ("A18", "", (None, "A32395"), "집으로 온 지로 고지서 요금을 내고 싶습니다.", [P(BK, "세금/공과금", "납부하기", "*")], ["70"]),
]
V1 = pd.read_csv(os.path.join(ROOT, "_트리테스트", "tasks_v1.csv"), dtype=str).fillna("").set_index("과제ID")
CATS = ["사고_및_보상_문의", "상품_가입_및_해지", "이체출금대출서비스", "잔고_및_거래내역"]
DLG = pd.concat([pd.read_csv(os.path.join(ROOT, c, "dialogs.csv"), dtype=str, usecols=["dialog_id", "first_customer"]).assign(category=c) for c in CATS])
HO = pd.read_csv(os.path.join(ROOT, "_동작", "holdout_split.csv"), dtype=str)
HO = set(zip(HO.loc[HO["split"] != "분석", "category"], HO.loc[HO["split"] != "분석", "dialog_id"]))
L3 = link3(AL)


def b_target(b):
    """고른 하려는 일이 길잡이에서 이어지는 앱 경로 (3단계 확인이면 그 경로, 아니면 입구)"""
    if b in L3 and L3[b]["kind"] != "alt":
        return tp(L3[b]["path"])
    return tp(" > ".join(AL[b])) if AL.get(b) else ""


def hit(path, answers):
    return any(path == a or (a.endswith("*") and path.startswith(a[:-1])) for a in answers)


rows = []
for tid, v1, src, text, ans, bans in TASKS:
    ans = [tp(a) for a in ans]
    if v1:
        r = V1.loc[v1]
        text, cat, did, orig = text or r["과제문"], r["원문_카테고리"], r["원문_대화ID"], r["원문"]
    else:
        cat, did = src
        m = DLG[DLG["dialog_id"] == did] if cat is None else DLG[(DLG["dialog_id"] == did) & (DLG["category"] == cat)]
        assert len(m) == 1, (tid, did, len(m))
        cat, orig = m.iloc[0]["category"], m.iloc[0]["first_customer"]
    assert (cat, did) in HO, (tid, "떼어 둔 대화가 아님", cat, did)
    for a in ans:
        assert a in A_LEAVES or (a.endswith("*") and any(x.startswith(a[:-1]) for x in A_LEAVES)), (tid, a)
    for b in bans:
        assert b in set(BS["B_ID"]), (tid, b)
    bt = [b_target(b) for b in bans]
    names = {w for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", text)}
    expose = sorted({w for w in names for a in ans for seg in a.split(" > ")[1:] if w in seg})
    rows.append({"과제ID": tid, "v1과제ID": v1, "과제문": text, "원문": orig, "원문_카테고리": cat, "원문_대화ID": did,
                 "정답_A": " | ".join(ans), "정답_B": ",".join(bans), "길잡이_연결": " | ".join(bt),
                 "길잡이연결이_정답에닿음": int(any(hit(x, ans) for x in bt)), "노출낱말": " ".join(expose)})
T = pd.DataFrame(rows)
T["묶음XY"] = ["X" if i % 2 == 0 else "Y" for i in range(len(T))]
T.to_csv(os.path.join(OUT, "tasks_v2_app.csv"), index=False, encoding="utf-8-sig")
T[["과제ID", "묶음XY"]].to_csv(os.path.join(OUT, "과제_배정_v2_app.csv"), index=False, encoding="utf-8-sig")
md = ["# 트리 테스트 v2 과제 (신한 슈퍼SOL 앱 기준, 2026-11-09)", "",
      "정답은 Claude 초안이다. 실험 전에 두 사람이 서로 보지 않고 확인한 뒤 맞춘다. '노출낱말' = 과제문 낱말 중 정답 메뉴 이름에도 있는 것.", "",
      "| 과제 | 과제문 | 원문 (떼어 둔 대화) | A 정답 (앱 메뉴) | B 정답 | 길잡이 연결이 정답에 닿음 |", "|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['과제ID']}{' (' + r['v1과제ID'] + ')' if r['v1과제ID'] else ''} | {r['과제문']} | {r['원문'][:60]} | "
              f"{'<br>'.join(a.replace(' > ', ' › ') for a in r['정답_A'].split(' | '))} | {r['정답_B']} | {'O' if r['길잡이연결이_정답에닿음'] else 'X — ' + r['길잡이_연결']} |")
open(os.path.join(OUT, "tasks_v2_app.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

json.dump(A, open(os.path.join(OUT, "tree_A_app.json"), "w", encoding="utf-8"), ensure_ascii=False)
json.dump(TB, open(os.path.join(OUT, "tree_B_app.json"), "w", encoding="utf-8"), ensure_ascii=False)
html = open(os.path.join(ROOT, "_트리테스트", "template_tree_test.html"), encoding="utf-8").read()
tasks = [{"id": r["과제ID"], "text": r["과제문"], "set": x} for r, x in zip(rows, T["묶음XY"])]
for key, val in [("/*TREE_A*/null", json.dumps(A, ensure_ascii=False)), ("/*TREE_B*/null", json.dumps(TB, ensure_ascii=False)),
                 ("/*TASKS*/[]", json.dumps(tasks, ensure_ascii=False)), ('/*VERSION*/""', json.dumps(VERSION))]:
    assert key in html, key
    html = html.replace(key, val, 1)
html = html.replace("<p>은행 앱의 '전체 메뉴'를 글자로만 보여 줍니다.", "<p>은행 앱(신한 슈퍼SOL)의 '전체 메뉴'를 글자로만 보여 줍니다. 맨 위는 은행·카드·증권 같은 탭입니다.", 1)
open(os.path.join(OUT, "트리테스트_v2_앱.html"), "w", encoding="utf-8").write(html)
print("나무 A: 탭", len(A["children"]), "| 끝 항목", len(A_LEAVES), "| 안쪽까지 펼친 메뉴", len(INNER))
print("나무 B: 하려는 일", len(BS), "| 과제", len(T), "| X", int((T["묶음XY"] == "X").sum()), "Y", int((T["묶음XY"] == "Y").sum()))
print("길잡이 연결이 정답에 닿는 과제", int(T["길잡이연결이_정답에닿음"].sum()), "/", len(T))
print(T.loc[T["노출낱말"] != "", ["과제ID", "노출낱말"]].to_string(index=False))
