"""2-1 연결 근거 등급 (2026-11-06). 결과: _메뉴/연결근거_등급.csv, _메뉴/연결근거_등급.md

하려는 일 72개(_메뉴/하려는일_연결표.csv)의 연결 메뉴마다 근거가 무엇인지 표시한다. 떼어 둔 대화(holdout)는 쓰지 않는다.
- 상담사 안내: 그 소주제의 분석 쪽 대화에서 상담사가 말한 메뉴 이름이 이 메뉴(또는 위·아래 단계)와 이름 유사도 0.5 이상으로 맞은 대화 수.
  menu_map_candidates_1106.py 의 A 근거와 같은 방식 (상담사 말 → 가장 비슷한 메뉴 항목 하나에 표)
- 의미 유사: '소주제 이름 + 대표 예시 3개'와 메뉴 경로 문장의 임베딩 코사인 순위 (허용 메뉴 전체 중, 기업 구간은 법인·기업 소주제만)
- 등급: ★★★ 상담사 안내 2건 이상 / ★★ 상담사 안내 1건 또는 의미 유사 10위 안 / ★ 판단 (위 둘 다 아님, Claude 가 메뉴 이름·위치를 보고 정함)
  메뉴가 없는 일(앱 메뉴 없음·다른 기관)은 '해당 없음'.
하려는 일의 등급 = 연결 메뉴들 중 가장 높은 등급.
"""
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from link_common_1106 import ROOT, agent_labels, bigr, is_corp_section, load_assign, load_md, load_nodes, related

nodes = load_nodes()
paths = [n["path"] for n in nodes]
BI = pd.read_csv(os.path.join(ROOT, "_메뉴", "하려는일_연결표.csv"), dtype=str).fillna("")
V = pd.read_csv(os.path.join(ROOT, "_사건트리", "subtopic_v2.csv")).fillna("")
DS, HO = load_assign()
hold = set(map(tuple, HO.loc[HO["split"] == "떼어둠", ["category", "dialog_id"]].values))

# ---------------------------------------------------------------- 상담사 안내 표 (분석 쪽만)
md = load_md().merge(DS[["category", "dialog_id", "번호"]], on=["category", "dialog_id"], how="inner")
md = md[[(c, d) not in hold for c, d in zip(md["category"], md["dialog_id"])]]
nb = [bigr(n["leaf"]) for n in nodes]
votes = defaultdict(Counter)
for _, r in md.iterrows():
    seen = set()
    for lab in agent_labels(r):
        b = bigr(lab)
        if len(b) < 2:
            continue
        sc = [len(b & x) / np.sqrt(len(b) * max(len(x), 1)) for x in nb]
        j = int(np.argmax(sc))
        if sc[j] >= 0.5 and j not in seen:
            votes[str(r["번호"])][paths[j]] += 1
            seen.add(j)

# ---------------------------------------------------------------- 의미 유사 순위
from sentence_transformers import SentenceTransformer  # noqa: E402
st = SentenceTransformer("jhgan/ko-sroberta-multitask")
NE = st.encode([p.replace(" > ", " ") for p in paths], normalize_embeddings=True, show_progress_bar=False)
vt = V.set_index("번호")
sub_text = {str(n): f"{r['소주제']} " + " ".join(r["예시"].split(" | ")[:3]) for n, r in vt.iterrows()}
SE = {k: v for k, v in zip(sub_text, st.encode(list(sub_text.values()), normalize_embeddings=True, show_progress_bar=False))}
corp = lambda name: bool(re.search(r"법인|기업", name))

rows = []
for r in BI.itertuples():
    lp = [p.strip() for p in r.메뉴경로.split(";") if p.strip()]
    if not lp:
        rows.append({"B_ID": r.B_ID, "대주제": r.대주제, "하려는일": r.하려는일, "상태": r.상태, "메뉴경로": "", "상담사안내": "", "의미순위": "",
                     "등급": "해당 없음", "근거": "앱 메뉴 없음·다른 기관"})
        continue
    allow = [i for i, n in enumerate(nodes) if not is_corp_section(n["section"]) or corp(r.소주제)]
    s = NE[allow] @ SE[r.소주제번호]
    order = [paths[allow[i]] for i in np.argsort(-s)]
    for p in lp:
        v = sum(c for q, c in votes[r.소주제번호].items() if related(p, q))
        rank = next((k + 1 for k, q in enumerate(order) if related(p, q)), None)
        g = "★★★" if v >= 2 else "★★" if v == 1 or (rank and rank <= 10) else "★"
        why = (f"상담사 안내 {v}건" if v else "") + (" · " if v and rank and rank <= 10 else "") + (f"의미 유사 {rank}위" if rank and rank <= 10 else "")
        rows.append({"B_ID": r.B_ID, "대주제": r.대주제, "하려는일": r.하려는일, "상태": r.상태, "메뉴경로": p, "상담사안내": v, "의미순위": rank,
                     "등급": g, "근거": why or "판단 (메뉴 이름·위치를 보고 정함)"})
E = pd.DataFrame(rows)
# 연결 확인(AI 페르소나 2명 상호 검토, 2026-11-07) 표시. 등급은 상담 근거 기준이라 바꾸지 않고 근거 문구에만 붙인다.
_RV = os.path.join(ROOT, "_메뉴", "link_review_페르소나_합의.csv")
if os.path.exists(_RV):
    RV = pd.read_csv(_RV, dtype=str).fillna("")
    ok = set(map(tuple, RV.loc[(RV["구분"] == "★ 판정") & RV["합의"].str.startswith("맞음"), ["B_ID", "메뉴경로"]].values))
    ad = set(map(tuple, RV.loc[(RV["구분"] == "추가 제안") & (RV["합의"] == "추가"), ["B_ID", "메뉴경로"]].values))
    E["근거"] = [w + (" · AI 페르소나 검토 맞음" if (b, p) in ok else " · AI 페르소나 검토에서 추가" if (b, p) in ad else "")
                for b, p, w in zip(E["B_ID"], E["메뉴경로"], E["근거"])]
E.to_csv(os.path.join(ROOT, "_메뉴", "연결근거_등급.csv"), index=False, encoding="utf-8-sig")

rank_of = {"★★★": 3, "★★": 2, "★": 1, "해당 없음": 0}
item = E.groupby("B_ID").agg(대주제=("대주제", "first"), 하려는일=("하려는일", "first"), 상태=("상태", "first"),
                             등급=("등급", lambda x: max(x, key=lambda g: rank_of[g]))).reset_index()
cnt = item["등급"].value_counts()
L = ["# 하려는 일 → 은행 메뉴 연결 근거 등급 (2026-11-06)", "",
     "스크립트: `_scripts/link_evidence_1106.py` (기준은 맨 위 설명). 떼어 둔 대화는 쓰지 않았다.", "",
     "| 등급 | 뜻 | 하려는 일 수 |", "|---|---|---|",
     f"| ★★★ | 상담사가 그 메뉴를 2번 이상 안내 | {cnt.get('★★★', 0)} |",
     f"| ★★ | 상담사 안내 1번, 또는 의미 유사 10위 안 | {cnt.get('★★', 0)} |",
     f"| ★ | 판단 (데이터 근거 약함, 사람 확인 권장) | {cnt.get('★', 0)} |",
     f"| 해당 없음 | 은행 메뉴가 없는 일 (방문·상담·다른 기관) | {cnt.get('해당 없음', 0)} |", "",
     "## ★ 판단으로만 연결된 메뉴 (사람 확인 권장)", "", "| 하려는 일 | 상태 | 메뉴 | 비고 |", "|---|---|---|---|"]
for r in E[E["등급"] == "★"].itertuples():
    L.append(f"| {r.하려는일} | {r.상태} | {r.메뉴경로} | 의미 순위 {r.의미순위 if r.의미순위 else '—'} |")
L += ["", "## 전체", "", "| B_ID | 대주제 | 하려는 일 | 상태 | 메뉴 | 등급 | 근거 |", "|---|---|---|---|---|---|---|"]
for r in E.itertuples():
    L.append(f"| {r.B_ID} | {r.대주제} | {r.하려는일} | {r.상태} | {r.메뉴경로 or '—'} | {r.등급} | {r.근거} |")
open(os.path.join(ROOT, "_메뉴", "연결근거_등급.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("하려는 일 등급", cnt.to_dict(), "| 메뉴 연결", int((E["메뉴경로"] != "").sum()), "| 메뉴별 등급", E["등급"].value_counts().to_dict())
