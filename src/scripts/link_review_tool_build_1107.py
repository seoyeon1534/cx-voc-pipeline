"""★ 연결 확인 도구 HTML 만들기 (2026-11-07). 결과: _메뉴/연결확인_도구.html → 사람이 저장한 link_review_사람N.csv

★ = 상담사 안내도 의미 유사 10위 안도 아니라 Claude 가 메뉴 이름·위치를 보고 정한 연결 (_메뉴/연결근거_등급.csv).
화면 하나 = ★ 메뉴가 하나 이상 걸린 하려는 일 하나. ★ 메뉴마다 맞음 / 빼기 / 모르겠음을 고르고,
더 맞는 메뉴가 있으면 추천 후보(의미 유사 상위, 이미 연결된 것 제외) 또는 전체 메뉴 검색으로 추가한다.
"""
import json
import os
import re

import numpy as np
import pandas as pd

from link_common_1106 import ROOT, is_corp_section, load_nodes

MD = os.path.join(ROOT, "_메뉴")
E = pd.read_csv(os.path.join(MD, "연결근거_등급.csv"), dtype=str).fillna("")
BI = pd.read_csv(os.path.join(MD, "하려는일_연결표.csv"), dtype=str).fillna("")
V = pd.read_csv(os.path.join(ROOT, "_사건트리", "subtopic_v2.csv"), dtype=str).fillna("").set_index("번호")
nodes = load_nodes()
paths = [n["path"] for n in nodes]

from sentence_transformers import SentenceTransformer  # noqa: E402
st = SentenceTransformer("jhgan/ko-sroberta-multitask")
NE = st.encode([p.replace(" > ", " ") for p in paths], normalize_embeddings=True, show_progress_bar=False)

items = []
for bid in [b for b in BI["B_ID"] if ((E["B_ID"] == b) & (E["등급"] == "★")).any()]:
    b = BI[BI["B_ID"] == bid].iloc[0]
    ex = [x.strip() for x in V.loc[b["소주제번호"], "예시"].split(" | ") if x.strip()][:3] if b["소주제번호"] in V.index else []
    links = [{"path": r["메뉴경로"], "grade": r["등급"], "why": r["근거"], "rank": r["의미순위"]} for _, r in E[E["B_ID"] == bid].iterrows()]
    corp = bool(re.search(r"법인|기업", b["소주제"]))
    allow = [i for i, n in enumerate(nodes) if not is_corp_section(n["section"]) or corp]
    q = st.encode([f"{b['하려는일']} {b['소주제']} " + " ".join(ex)], normalize_embeddings=True, show_progress_bar=False)[0]
    linked = {l["path"] for l in links}
    cand = [paths[allow[i]] for i in np.argsort(-(NE[allow] @ q)) if paths[allow[i]] not in linked][:8]
    items.append({"id": bid, "big": b["대주제"], "mid": b["중주제"], "sub": b["소주제"], "task": b["하려는일"], "state": b["상태"],
                  "split": b["나눈근거"], "ex": ex, "links": links, "cand": cand})

html = open(os.path.join(MD, "template_link_review.html"), encoding="utf-8").read()
for k, v in [("/*ITEMS*/[]", items), ("/*PATHS*/[]", paths)]:
    assert k in html, k
    html = html.replace(k, json.dumps(v, ensure_ascii=False), 1)
out = os.path.join(MD, "연결확인_도구.html")
open(out, "w", encoding="utf-8").write(html)
print("하려는 일", len(items), "| ★ 메뉴", sum(l["grade"] == "★" for it in items for l in it["links"]), "| 전체 메뉴", len(paths),
      "|", round(os.path.getsize(out) / 1024), "KB")
