"""트리 테스트 v2(신한 슈퍼SOL 앱) 채점 (2026-11-09). 결과: _트리테스트/v2_앱/결과_요약.md, 결과_과제별.csv, 결과_응답별.csv

사용: python tree_score_app_1109.py                    (기본: _트리테스트/v2_앱/결과/*.csv)
      python tree_score_app_1109.py --results 폴더 --out 폴더   (시험용)
채점 (정답은 tasks_v2_app.csv — 두 사람이 확인해 고친 뒤 쓴다)
- A 성공: 고른 경로가 정답_A 중 하나 ('… > *' 는 그 메뉴 안 아무 항목).
- B 성공: 고른 하려는 일이 정답_B 중 하나.
- B 연결 성공: 고른 하려는 일의 앱 연결(3단계 확인이면 그 항목, 아니면 입구 메뉴)이 정답_A에 닿음. 다른 하려는 일을 골랐어도 같은 화면으로 가면 성공.
- 직행: 성공 + 되돌아감 0. 첫 클릭 정답: A는 처음 고른 탭이 정답 탭, B는 처음 고른 분야가 정답 하려는 일의 분야(또는 급해요에 있음).
- 연습 문제(P-A, P-B)는 뺀다.
"""
import argparse
import glob
import math
import os
import sys

import pandas as pd

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
TT = os.path.join(ROOT, "_트리테스트", "v2_앱")
sys.path.insert(0, os.path.join(ROOT, "_scripts"))
from app_inner_1109 import link3  # noqa: E402
from app_menu_1107 import app_link  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(TT, "결과"))
ap.add_argument("--out", default=TT)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

TASK = pd.read_csv(os.path.join(TT, "tasks_v2_app.csv"), dtype=str).fillna("").set_index("과제ID")
BI = pd.read_csv(os.path.join(ROOT, "_메뉴", "하려는일_연결표.csv"), dtype=str).fillna("").set_index("B_ID")
AL = app_link()
L3 = link3(AL)


def tp(path):
    seg = path.split(" > ")
    return " > ".join(seg[:1] + seg[2:])


def b_target(b):
    if b in L3 and L3[b]["kind"] != "alt":
        return tp(L3[b]["path"])
    return tp(" > ".join(AL[b])) if AL.get(b) else ""


def hit(path, answers):
    return bool(path) and any(path == a or (a.endswith("*") and path.startswith(a[:-1])) for a in answers)


files = sorted(glob.glob(os.path.join(args.results, "*.csv")))
if not files:
    sys.exit(f"결과 파일이 없습니다: {args.results}")
R = pd.concat([pd.read_csv(f, dtype=str).fillna("") for f in files], ignore_index=True)
R = R[(R["연습"] != "1") & (R["과제ID"].isin(TASK.index))].copy()
R = R.drop_duplicates(["참가자", "과제ID", "나무"], keep="last")
for c in ["못찾음", "되돌아감", "클릭수"]:
    R[c] = R[c].astype(int)
R["걸린초"] = R["걸린초"].astype(float)
ans = {t: TASK.at[t, "정답_A"].split(" | ") for t in TASK.index}
bans = {t: TASK.at[t, "정답_B"].split(",") for t in TASK.index}
big_of = BI["대주제"].to_dict()
urgent = set(BI.index[BI["긴급"] == "True"])


def score(r):
    t = r["과제ID"]
    if r["나무"] == "A":
        ok = hit(r["고른경로"], ans[t])
        first_ok = r["첫클릭"].split(" > ")[0] in {a.split(" > ")[0] for a in ans[t]}
        return pd.Series({"성공": int(ok), "B연결성공": None, "첫클릭정답": int(first_ok)})
    b = r["고른B_ID"]
    ok = b in bans[t]
    link_ok = hit(b_target(b), ans[t]) if b else False
    first = r["첫클릭"].split(" > ")[0]
    first_ok = any(first == big_of.get(x) or (first == "급해요" and x in urgent) for x in bans[t])
    return pd.Series({"성공": int(ok), "B연결성공": int(link_ok), "첫클릭정답": int(first_ok)})


R = pd.concat([R, R.apply(score, axis=1)], axis=1)
R["직행"] = ((R["성공"] == 1) & (R["되돌아감"] == 0)).astype(int)
R.to_csv(os.path.join(args.out, "결과_응답별.csv"), index=False, encoding="utf-8-sig")

rows = []
for t in TASK.index:
    row = {"과제ID": t, "과제문": TASK.at[t, "과제문"]}
    for tree in ["A", "B"]:
        g = R[(R["과제ID"] == t) & (R["나무"] == tree)]
        row[f"{tree}_응답"] = len(g)
        row[f"{tree}_성공률"] = round(g["성공"].mean(), 3) if len(g) else None
        row[f"{tree}_못찾음"] = round(g["못찾음"].mean(), 3) if len(g) else None
        row[f"{tree}_중앙초"] = round(g["걸린초"].median(), 1) if len(g) else None
        if tree == "A" and len(g):
            wrong = g[(g["성공"] == 0) & (g["못찾음"] == 0)]["고른경로"].value_counts().head(3)
            row["A_잘못간곳"] = " / ".join(f"{k}({v})" for k, v in wrong.items())
        if tree == "B" and len(g):
            row["B_연결성공률"] = round(g["B연결성공"].mean(), 3)
    rows.append(row)
PT = pd.DataFrame(rows)
PT.to_csv(os.path.join(args.out, "결과_과제별.csv"), index=False, encoding="utf-8-sig")

# 과제별 부호 검정 (B 성공률 > A 성공률 인 과제 수)
both = PT.dropna(subset=["A_성공률", "B_성공률"])
pos, neg = int((both["B_성공률"] > both["A_성공률"]).sum()), int((both["B_성공률"] < both["A_성공률"]).sum())
n = pos + neg
p_sign = min(1.0, 2 * sum(math.comb(n, k) for k in range(max(pos, neg), n + 1)) / 2 ** n) if n else None


def summ(tree):
    g = R[R["나무"] == tree]
    d = {"응답": len(g), "성공률": g["성공"].mean(), "직행률": g["직행"].mean(), "첫 클릭 정답": g["첫클릭정답"].mean(),
         "못 찾겠어요": g["못찾음"].mean(), "걸린 시간 중앙값(초)": g["걸린초"].median(), "클릭 수 평균": g["클릭수"].mean()}
    if tree == "B":
        d["연결 성공률(같은 화면에 닿음)"] = g["B연결성공"].mean()
    return d


SA, SB = summ("A"), summ("B")
fmt = lambda k, v: (f"{v:.0%}" if "률" in k or "정답" in k or "찾겠" in k else (f"{v:.1f}" if isinstance(v, float) else str(v))) if v == v and v is not None else "-"  # noqa: E731
md = ["# 트리 테스트 v2 결과 (신한 슈퍼SOL 앱 vs 금융 길잡이)", "",
      f"참가자 {R['참가자'].nunique()}명, 응답 {len(R)}개 (연습 제외). 결과 파일 {len(files)}개.", "",
      "| 지표 | A 앱 전체메뉴 | B 금융 길잡이 |", "|---|---|---|"]
for k in SA:
    md.append(f"| {k} | {fmt(k, SA[k])} | {fmt(k, SB[k])} |")
md.append(f"| 연결 성공률(같은 화면에 닿음) | - | {fmt('률', SB['연결 성공률(같은 화면에 닿음)'])} |")
md += ["", f"과제별 비교: B가 높은 과제 {pos}개, A가 높은 과제 {neg}개, 같음 {len(both) - n}개. 부호 검정 p = {p_sign:.3f}" if p_sign is not None else "", "",
       "## 과제별", "", "| 과제 | 과제문 | A 성공 | B 성공 | A에서 잘못 간 곳 |", "|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['과제ID']} | {r['과제문']} | {fmt('률', r['A_성공률']) if r['A_응답'] else '-'} ({r['A_응답']}) | "
              f"{fmt('률', r['B_성공률']) if r['B_응답'] else '-'} ({r['B_응답']}) | {r.get('A_잘못간곳', '')} |")
md += ["", "정답은 tasks_v2_app.csv. 앱 나무는 녹화로 안쪽을 확인한 17개 메뉴만 한 단계 더 펼쳤고 나머지 메뉴는 끝 항목이다."]
open(os.path.join(args.out, "결과_요약.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md[:14]))
