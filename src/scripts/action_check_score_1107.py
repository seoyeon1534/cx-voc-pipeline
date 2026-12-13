"""동작 확인 채점 (2026-11-07).
  1차: python action_check_score_1107.py      → action_check_사람1/2.csv → 동작확인_결과.md, 동작확인_채점.csv (사전 v1, 개발용)
  2차: python action_check_score_1107.py 2차  → action_check_2차_사람1/2.csv → 동작확인_결과_2차.md, 동작확인_채점_2차.csv (사전 v2, 보고용)
  합의가 필요한 건은 사람1 판정을 따른다 (2026-11-07 사용자 결정).

- 표본: 대표 동작별 7~8건 층화 (action_check_sample.csv). 사람 두 명이 따로 판정 (맞음 / 일부 / 틀림 + 맞는 동작).
- 정답 동작 집합: '맞음'이면 잡힌 동작 전부, '일부'·'틀림'이면 사람이 고른 '맞는 동작'.
- 지표 (사람마다, 그리고 두 사람이 같은 판정을 한 건만):
  · 대표 동작 정확도 = 대표 동작이 정답 집합에 있음
  · 잡힌 동작 정밀도 = |잡힘 ∩ 정답| / |잡힘|, 재현율 = |잡힘 ∩ 정답| / |정답|
  · 전체 추정치는 대표 동작별 정확도를 실제 대화(16,285건) 속 대표 동작 비율로 가중한다 (층화 표본이라 단순 평균은 드문 동작을 과대 반영).
- 사람 간 일치: 판정 3분류 코헨 카파, 맞음/아님 2분류 카파, 정답 동작 집합이 완전히 같은 비율.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from action_lexicon import ORDER

AD = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석\_동작"
J, K = "판정(맞음/틀림/일부)", "맞는 동작(틀림·일부일 때)"
ROUND = sys.argv[1] if len(sys.argv) > 1 else ""
PRE, SUF = (f"{ROUND}_", f"_{ROUND}") if ROUND else ("", "")
R = {w: pd.read_csv(os.path.join(AD, f"action_check_{PRE}{w}.csv"), dtype=str).fillna("") for w in ["사람1", "사람2"]}
a, b = R["사람1"], R["사람2"]
N = len(a)
assert (a["dialog_id"] == b["dialog_id"]).all()
split = lambda x: {y.strip() for y in x.split(" / ") if y.strip()}


def gold(r):
    return split(r["잡힌동작"]) if r[J] == "맞음" else split(r[K])


S = a[["순번", "category", "dialog_id", "고객발화", "대표동작", "잡힌동작"]].copy()
for w, d in R.items():
    S[f"{w}_판정"] = d[J]
    S[f"{w}_정답"] = [" / ".join(sorted(gold(r), key=ORDER.index)) for _, r in d.iterrows()]
    S[f"{w}_대표맞음"] = [r["대표동작"] in gold(r) for _, r in d.iterrows()]
    S[f"{w}_정밀"] = [len(split(r["잡힌동작"]) & gold(r)) / max(len(split(r["잡힌동작"])), 1) for _, r in d.iterrows()]
    S[f"{w}_재현"] = [len(split(r["잡힌동작"]) & gold(r)) / len(gold(r)) if gold(r) else np.nan for _, r in d.iterrows()]
    S[f"{w}_메모"] = d["메모"]
S["판정같음"] = S["사람1_판정"] == S["사람2_판정"]
S["정답같음"] = S["사람1_정답"] == S["사람2_정답"]
S.to_csv(os.path.join(AD, f"동작확인_채점{SUF}.csv"), index=False, encoding="utf-8-sig")

# 실제 대표 동작 비율 (가중치)
DA = pd.read_csv(os.path.join(AD, "dialog_actions.csv"), dtype=str).fillna("")
pop = DA["primary"].value_counts(normalize=True)

k3 = cohen_kappa_score(a[J], b[J])
k2 = cohen_kappa_score(a[J] == "맞음", b[J] == "맞음")
kp = cohen_kappa_score(S["사람1_대표맞음"], S["사람2_대표맞음"])
both = S["판정같음"] & S["정답같음"]

per = S.groupby("대표동작").agg(n=("순번", "size"), 사람1=("사람1_대표맞음", "mean"), 사람2=("사람2_대표맞음", "mean"),
                              정밀1=("사람1_정밀", "mean"), 정밀2=("사람2_정밀", "mean"))
per["평균"] = (per["사람1"] + per["사람2"]) / 2
per["대화비율"] = [pop.get(x, 0) for x in per.index]
per = per.reindex([x for x in ORDER if x in per.index])
wacc = {w: float((per[w] * per["대화비율"]).sum() / per["대화비율"].sum()) for w in ["사람1", "사람2"]}
wprec = {w: float((per[f"정밀{w[-1]}"] * per["대화비율"]).sum() / per["대화비율"].sum()) for w in ["사람1", "사람2"]}

# 대표 동작이 틀린 경우: 잡힌 대표 → 사람이 고른 정답 (두 사람 모두 틀렸다고 한 건)
wrong = S[~S["사람1_대표맞음"] & ~S["사람2_대표맞음"]]

pct = lambda x: f"{x:.0%}"
L = [f"# 동작 확인 {ROUND or '1차'} {N}건 결과 (2026-11-07)", "",
     f"스크립트: `_scripts/action_check_score_1107.py` (방법은 맨 위 설명). 행별 채점: `_동작/동작확인_채점{SUF}.csv`. 합의가 필요한 건은 사람1 판정을 따른다.", "",
     "## 1. 사람 간 일치", "",
     f"- 판정(맞음/일부/틀림)이 같은 건: {int(S['판정같음'].sum())}/{N}, 코헨 카파 **{k3:.2f}**",
     f"- 맞음 대 아님 2분류 카파 {k2:.2f}, '대표 동작이 맞는가' 카파 {kp:.2f}",
     f"- 판정과 정답 동작 집합까지 모두 같은 건: {int(both.sum())}/{N}",
     "- 해석 기준 (Landis & Koch 1977 / McHugh 2012): 0.81 이상 '거의 완벽', 0.61~0.80 '상당한 일치'.", "",
     "## 2. 사전이 잡은 동작이 맞는가", "",
     f"- 대표 동작 정확도 (실제 대화 비율로 가중): 사람1 **{pct(wacc['사람1'])}**, 사람2 **{pct(wacc['사람2'])}**",
     f"- 대표 동작 정확도 (표본 단순): 사람1 {pct(S['사람1_대표맞음'].mean())}, 사람2 {pct(S['사람2_대표맞음'].mean())}",
     f"- 잡힌 동작 정밀도 (가중): 사람1 {pct(wprec['사람1'])}, 사람2 {pct(wprec['사람2'])} / 재현율 (단순): 사람1 {pct(S['사람1_재현'].mean())}, 사람2 {pct(S['사람2_재현'].mean())}",
     "- 주의: 동작마다 7~8건이라 동작별 값은 ±15~35%p 정도 흔들릴 수 있다 (95% 신뢰구간). 순위를 보는 용도로 쓴다.", "",
     "| 대표 동작 | 표본 | 사람1 | 사람2 | 평균 | 실제 대화 비율 |", "|---|---|---|---|---|---|"]
for x, r in per.iterrows():
    L.append(f"| {x} | {r.n} | {pct(r.사람1)} | {pct(r.사람2)} | **{pct(r.평균)}** | {pct(r.대화비율)} |")
L += ["", "## 3. 두 사람 모두 대표 동작이 틀렸다고 한 건", "",
      "| 순번 | 고객 발화 | 잡힌 대표 | 사람1 정답 | 사람2 정답 | 메모 |", "|---|---|---|---|---|---|"]
for r in wrong.itertuples():
    memo = " / ".join(m for m in [r.사람1_메모, r.사람2_메모] if m)
    L.append(f"| {r.순번} | {r.고객발화[:60]} | {r.대표동작} | {r.사람1_정답 or '—'} | {r.사람2_정답 or '—'} | {memo[:90]} |")
L += ["", "## 4. 두 사람 판정이 다른 건 (합의 필요)", "",
      "| 순번 | 고객 발화 | 잡힌 동작 | 사람1 | 사람2 |", "|---|---|---|---|---|"]
for r in S[~both].itertuples():
    L.append(f"| {r.순번} | {r.고객발화[:60]} | {r.잡힌동작} | {r.사람1_판정}: {r.사람1_정답 or '—'} | {r.사람2_판정}: {r.사람2_정답 or '—'} |")
open(os.path.join(AD, f"동작확인_결과{SUF}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print(f"kappa3 {k3:.3f} kappa2 {k2:.3f} kappa_primary {kp:.3f} both {int(both.sum())}")
print("weighted acc", wacc, "prec", wprec, "| simple", S["사람1_대표맞음"].mean(), S["사람2_대표맞음"].mean())
print(per[["n", "평균", "대화비율"]].round(2).to_string())
print("both-wrong", len(wrong))
