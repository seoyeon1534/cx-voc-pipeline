"""동작 확인 도구 HTML 만들기 (2026-11-06). 결과: _동작/동작확인_도구.html

action_check_sample.csv(동작별 7건씩 뽑은 100건)를 클릭으로 판정하는 도구. 판정 결과는 같은 열 형식의 CSV
(action_check_사람N.csv)로 저장된다. 동작 설명은 action_lexicon.py 의 사전에서 만든다.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from action_lexicon import ACTIONS, ASK, ORDER  # noqa: E402

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
AD = os.path.join(ROOT, "_동작")
# 차수: python action_check_tool_build_1106.py 2차 → action_check_sample_2차.csv → 동작확인_도구_2차.html (저장 파일 action_check_2차_사람N.csv)
ROUND = sys.argv[1] if len(sys.argv) > 1 else ""
SRC = f"action_check_sample_{ROUND}.csv" if ROUND else "action_check_sample.csv"
C = pd.read_csv(os.path.join(AD, SRC), dtype=str).fillna("")

DESC = {  # 사람이 읽는 짧은 설명 (사전의 대표 낱말)
    ASK: "다른 동작 없이 조건·방법·가능 여부를 묻기만 함 (예: 대출 받을 수 있나요?)",
}
for name, a in ACTIONS.items():
    words = sorted(a["nouns"])[:6] + sorted(a["verbs"])[:3]
    DESC[name] = "대표 낱말: " + ", ".join(words)
rows = [{"no": r["순번"], "cat": r["category"], "id": r["dialog_id"], "subno": r["sub"], "sub": r["소주제"], "text": r["고객발화"],
         "acts": [x for x in r["잡힌동작"].split(" / ") if x], "main": r["대표동작"]} for _, r in C.iterrows()]
acts = [{"name": n, "desc": DESC[n]} for n in ORDER]
html = open(os.path.join(AD, "template_action_check.html"), encoding="utf-8").read()
for k, v in [("/*ROWS*/[]", rows), ("/*ACTIONS*/[]", acts), ('/*SRC*/""', SRC), ('/*ROUND*/""', f"{ROUND}_" if ROUND else "")]:
    assert k in html, k
    html = html.replace(k, json.dumps(v, ensure_ascii=False), 1)
out = os.path.join(AD, f"동작확인_도구_{ROUND}.html" if ROUND else "동작확인_도구.html")
open(out, "w", encoding="utf-8").write(html)
print("문장", len(rows), "| 동작", len(acts), "|", round(os.path.getsize(out) / 1024), "KB")
