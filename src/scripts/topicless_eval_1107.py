"""1-2 토픽 없는 대화 처리 검토 (2026-11-07). 결과: 표준출력 (정리는 _사건트리/토픽없음_및_배정오류_1107.md)

토픽 없는 대화(소주제 없음 5,752건, 35%)를 자동으로 가까운 소주제에 붙일 수 있는지 본다.
1 방법 비교: 소주제 중심(임베딩) / 글자 n-그램 TF-IDF 중심 / 둘 섞기 / k-최근접 대화 투표(임베딩·TF-IDF·둘 다).
  중심·이웃은 분석 쪽(떼어 두지 않은) 배정 대화로만 만든다.
  평가 ① 떼어 둔 대화 중 소주제가 있는 것 800건 (정답 = 지금 배정) — 토픽에 든 대화라 쉬운 시험
  평가 ② 떼어 둔 대화 중 상담사가 메뉴를 안내했고 소주제가 없는 21건 (정답 = Claude 판정 GOLD)
2 무작위 표본: 분석 쪽 소주제 없는 대화 100건(카테고리별 25)을 Claude 가 읽고 판정한 표(_사건트리/토픽없음_표본100_판정.csv)로
  '있는 소주제 / 새 일 / 범위 밖' 비율과, 임베딩 중심 배정의 정확도를 1·2위 차이(margin)별로 본다.
3 아직 소주제가 없는 일 후보의 대화 수 (낱말 기준).
(명사 키워드 투표도 시험했으나 ② 21건 중 1건만 맞아 뺐다.)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

SK = r"C:\Users\USER\.claude\skills\callcenter-voc\scripts"
sys.path.insert(0, SK)
from common import strip_preamble  # noqa: E402
from sx_sensitivity import load_scope  # noqa: E402

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
os.chdir(ROOT)
df, dirs = load_scope(".", "pooled")
emb = normalize(np.vstack([np.load(os.path.join(d, "embeddings.npy")) for _, d in dirs]).astype(np.float32))
ds = pd.read_csv("_사건트리/dialog_subtopic.csv", dtype=str)
ho = pd.read_csv("_동작/holdout_split.csv", dtype=str)
df = df.merge(ds[["category", "dialog_id", "번호"]], on=["category", "dialog_id"], how="left") \
       .merge(ho[["category", "dialog_id", "split"]], on=["category", "dialog_id"], how="left")
df["split"] = df["split"].fillna("분석")
txt = [strip_preamble(t if isinstance(t, str) else "")[0] or (t if isinstance(t, str) else "") for t in df["first2_customer"]]
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=3, sublinear_tf=True).fit_transform(txt)

subs = sorted(df["번호"].dropna().unique(), key=int)
SUB = np.array(subs)
idx = {s: i for i, s in enumerate(subs)}
tr = (df["번호"].notna() & (df["split"] == "분석")).values
ytr = df.loc[tr, "번호"].values
CE = normalize(np.vstack([emb[tr][ytr == s].mean(0) for s in subs]))
CT = normalize(np.vstack([np.asarray(X[tr][ytr == s].mean(0)).ravel() for s in subs]))
V = pd.read_csv("_사건트리/subtopic_v2.csv", dtype=str).set_index("번호")["소주제"]


def knn(S, k=15):
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    out = np.zeros((len(S), len(subs)))
    for i in range(len(S)):
        for j in nn[i]:
            out[i, idx[ytr[j]]] += S[i, j]
    return out / np.maximum(out.sum(1, keepdims=True), 1e-9)


def scores(rows):
    e, t = emb[rows], X[rows]
    o = {"임베딩 중심": e @ CE.T, "TF-IDF 중심": np.asarray((t @ CT.T))}
    o["둘 섞기"] = 0.5 * o["임베딩 중심"] + 0.5 * o["TF-IDF 중심"]
    o["k-최근접(임베딩)"] = knn(e @ emb[tr].T)
    o["k-최근접(TF-IDF)"] = knn((t @ X[tr].T).toarray())
    o["k-최근접(둘 다)"] = 0.5 * o["k-최근접(임베딩)"] + 0.5 * o["k-최근접(TF-IDF)"]
    return o


# ② 상담사 안내가 있는 떼어 둔 대화 중 소주제 없는 21건 (+정답 없는 1건). 정답은 Claude 판정
GOLD = {"A19930": "3", "A30555": "1", "A31089": "62", "A31468": "62", "A32227": "62", "A17603": "62", "A5186": "3", "A6720": "38",
        "A12423": "38", "A17579": "32", "A18213": None, "A28794": "67", "A29283": "67", "A29750": "53", "A29840": "21", "A29932": "67",
        "A31305": "34", "A7313": "27", "A17371": "19", "A18572": "15", "A18574": "50", "A30014": "18"}
h = np.random.default_rng(0).choice(np.where((df["번호"].notna() & (df["split"] == "떼어둠")).values)[0], 800, replace=False)
g = np.array([df.index[df["dialog_id"] == d][0] for d in GOLD])
yg = [GOLD[d] for d in GOLD]
sh, sg = scores(h), scores(g)
print("## 1 방법 비교")
print("| 방법 | ① 토픽 있는 떼어 둔 대화 800건 정확도 | ② 토픽 없는 상담사 안내 대화 21건 |")
for m in sh:
    ph, pg = SUB[sh[m].argmax(1)], SUB[sg[m].argmax(1)]
    ok = [p == y for p, y in zip(pg, yg) if y is not None]
    print(f"| {m} | {np.mean(ph == df['번호'].values[h]):.0%} | {sum(ok)}/{len(ok)} |")

# 2 무작위 표본 100건
S = pd.read_csv("_사건트리/토픽없음_표본100_판정.csv", dtype=str)
r = np.array([df.index[(df["category"] == c) & (df["dialog_id"] == d)][0] for c, d in zip(S["category"], S["dialog_id"])])
se = emb[r] @ CE.T
o = np.argsort(-se, 1)
S["near"] = SUB[o[:, 0]]
S["margin"] = se[np.arange(len(r)), o[:, 0]] - se[np.arange(len(r)), o[:, 1]]
S["ok"] = S["near"] == S["Claude판정"]
kind = S["Claude판정"].map(lambda x: "새 일" if x == "N" else "범위 밖" if x == "X" else "있는 소주제")
print("\n## 2 무작위 표본 100건 (Claude 판정)")
print(kind.value_counts().to_dict())
fit = S[kind == "있는 소주제"]
print(f"있는 소주제 {len(fit)}건 중 임베딩 중심이 맞힌 것 {int(fit['ok'].sum())}건")
print("| 1·2위 차이 ≥ | 남는 대화 | 정확도 |")
for t in [0, .02, .04, .06, .08]:
    k = S[S["margin"] >= t]
    print(f"| {t:.2f} | {len(k)} | {k['ok'].mean():.0%} |")

# 3 소주제가 없는 일 후보
print("\n## 3 소주제가 없는 일 후보 (첫 두 발화 낱말 기준, 전체 16,298건)")
for name, pat in [("공과금·지로·세금 내기", r"공과금|지로|지방세|국세|세금\s*납부|재산세|자동차세|전기\s*요금|가스\s*요금"),
                  ("막힌 계좌 풀기 (장기 미사용·거래 제한·압류)", r"장기\s*미사용|거래\s*제한|출금\s*제한|이체\s*제한|지급\s*정지|압류"),
                  ("명의·개명·주소·연락처 변경", r"개명|명의\s*변경|주소\s*변경|연락처\s*변경|전화번호\s*변경|고객\s*정보\s*변경")]:
    m = pd.Series(txt).str.contains(pat).values
    print(f"- {name}: {int(m.sum())}건 (소주제 없음 {int((m & df['번호'].isna().values).sum())}), 지금 소주제 {df.loc[m, '번호'].value_counts().head(3).to_dict()}")
