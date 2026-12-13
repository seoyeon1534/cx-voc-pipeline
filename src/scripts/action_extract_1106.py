"""동작 추출 + 트리 테스트 과제 후보 (2026-11-06). 결과: 02.분석/_동작/, 02.분석/_트리테스트/

목적: 소주제(상황) 안에서 고객이 '하려는 동작'을 데이터로 뽑아, 동작마다 가는 메뉴가 다르면 소주제를 동작 단위로 나눈다.

단계
 0 떼어 둔 대화(hold-out): 같은 문장은 같은 쪽에 두고, 소주제별로 20%를 떼어 둔다 (seed 42).
   소주제 대표 예시로 쓴 대화는 항상 분석 쪽에 둔다. 떼어 둔 대화는 동작 정의·메뉴 매칭에 쓰지 않고 트리 테스트 과제로만 쓴다.
 1 형태소: 첫 두 고객 발화(앞말 정제 후)를 kiwi로 나눈다. 사용자 사전은 넣지 않는다 (동작 명사가 고유명사로 묶이지 않게).
 2 동작 사전(ACTIONS): 동작마다 '동작 명사'(해지·발급 …)와 '동사 어간'(바꾸·잃어버리 …)을 둔다. 사전은 1차 빈도표(_동작/verb_freq.csv)를 보고 만들었다.
   - 명사가 다른 명사를 꾸미면(이체+한도, 이체+내역, 잔액+증명서) 세지 않고 뒤 명사(머리)만 센다.
   - 과거형(…했는데 / …한)은 원하는 동작이 아니라 이미 일어난 상황으로 보고 뺀다. 단 분실·오류·잘못 보냄은 원래 과거 사건이라 뺀지 않는다.
   - '안 됨'은 앱·이체·로그인 같은 전자금융 낱말과 함께 나올 때만 센다 (보험의 '보상 안 되나요'와 구분).
   - 어느 동작에도 안 걸리면 '알아보기(질문)'.
 3 소주제별 동작 비율(한 대화에 동작 여러 개 가능). 비율 20% 이상이고 대화 15건 이상인 동작이 동작 단위 후보다.
   동작마다 메뉴가 실제로 다른지는 매칭 단계에서 Claude가 판정한다 (같으면 나누지 않는다).
 4 대표 예시: (소주제 × 동작) 대화 중 임베딩 중심에 가장 가까운 3건.
 5 트리 테스트 과제 후보: 떼어 둔 대화 중 은행 범위 소주제마다 중심에 가까운 5건 + 정답(은행 메뉴 경로, 길잡이 경로).
"""
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\USER\.claude\skills\callcenter-voc\scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import strip_preamble  # noqa: E402
from kiwipiepy import Kiwi  # noqa: E402

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
OUT = os.path.join(ROOT, "_동작")
TT = os.path.join(ROOT, "_트리테스트")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TT, exist_ok=True)
CATS = ["사고_및_보상_문의", "상품_가입_및_해지", "이체출금대출서비스", "잔고_및_거래내역"]
SEED, HOLD, SHARE_MIN, N_MIN = 42, 0.2, 0.2, 15

from action_lexicon import ACTIONS, ASK, NOUN_TAGS, ORDER, WHERE, actions_of  # noqa: E402  (동작 사전)

# ---------------------------------------------------------------- 데이터
V = pd.read_csv(os.path.join(ROOT, "_사건트리", "subtopic_v2.csv")).fillna("")
DS = pd.read_csv(os.path.join(ROOT, "_사건트리", "dialog_subtopic.csv"), dtype={"dialog_id": str})  # 대화 → 소주제 번호 (v2.1)
pdlg = pd.read_csv(os.path.join(ROOT, "_사건트리", "pooled_dialogs.csv"), dtype=str)
# dialogs.csv 의 category 는 띄어쓰기 표기라 폴더 이름(밑줄)으로 맞춘다
dl = pd.concat([pd.read_csv(os.path.join(ROOT, c, "dialogs.csv"), dtype=str, usecols=["dialog_id", "first_customer", "first2_customer"]).assign(category=c) for c in CATS])
D = pdlg.merge(dl, on=["category", "dialog_id"], how="left")
D["text"] = [strip_preamble(t if isinstance(t, str) else "")[0] for t in D["first2_customer"]]
D["text1"] = [strip_preamble(t if isinstance(t, str) else "")[0] for t in D["first_customer"]]
D = D.merge(DS[["category", "dialog_id", "번호"]], on=["category", "dialog_id"], how="left")
D["sub"] = D["번호"].fillna(-1).astype(int)
D = D[D["text"].str.len() > 0].reset_index(drop=True)
print("대화", len(D), "| 소주제 배정", int((D["sub"] > 0).sum()))
assert len(D) > 15000, "대화 병합이 덜 됐다"

# ---------------------------------------------------------------- 0 떼어 두기
examples = set()
for s in V["예시"]:
    examples.update(x.strip() for x in s.split(" | ") if x.strip())
HOLD_FILE = os.path.join(OUT, "holdout_split.csv")
FIXED = os.path.exists(HOLD_FILE)
rng = np.random.default_rng(SEED)
D["split"] = "분석"
if FIXED:  # 2026-11-06 처음 나눈 것을 고정한다. 소주제 배정이 바뀌어도 평가용 대화는 그대로
    HS = pd.read_csv(HOLD_FILE, dtype=str)
    hold_keys = set(map(tuple, HS.loc[HS["split"] == "떼어둠", ["category", "dialog_id"]].values))
    D.loc[[(c, d) in hold_keys for c, d in zip(D["category"], D["dialog_id"])], "split"] = "떼어둠"
for sub, g in ([] if FIXED else D.groupby("sub")):
    texts = [t for t in g["text"].unique() if t not in examples]
    rng.shuffle(texts)
    hold = set(texts[: int(round(len(texts) * HOLD))])
    D.loc[g.index[g["text"].isin(hold)], "split"] = "떼어둠"
if not FIXED:
    D[["category", "dialog_id", "sub", "split"]].to_csv(HOLD_FILE, index=False, encoding="utf-8-sig")
print("떼어 둔 대화", int((D["split"] == "떼어둠").sum()))

# ---------------------------------------------------------------- 1~2 형태소와 동작
kiwi = Kiwi()
toks_all = list(kiwi.tokenize(D["text"].tolist()))
D["actions"] = [actions_of(t, tk) for t, tk in zip(D["text"], toks_all)]
D["primary"] = D["actions"].map(lambda a: min(a, key=ORDER.index))
D["where"] = D["text"].map(lambda t: bool(WHERE.search(t)))
D.assign(actions=D["actions"].map(" / ".join))[["category", "dialog_id", "sub", "split", "actions", "primary", "where"]] \
    .to_csv(os.path.join(OUT, "dialog_actions.csv"), index=False, encoding="utf-8-sig")

# 동사 빈도표 (사전 검토용): 동사 어간 / 동작 명사+하다. 사전에 없는 것 표시
lex = set().union(*[a["verbs"] | a["nouns"] for a in ACTIONS.values()])
vf, vex = Counter(), {}
for t, tk in zip(D["text"], toks_all):
    seen = set()
    for j, x in enumerate(tk):
        lem = None
        if x.tag.split("-")[0] == "VV":
            lem = x.form
        elif x.tag in ("NNG", "XR") and j + 1 < len(tk) and tk[j + 1].tag == "XSV":
            lem = x.form
        if lem and lem not in seen:
            seen.add(lem)
            vf[lem] += 1
            vex.setdefault(lem, t[:60])
pd.DataFrame([{"어간": w, "대화수": n, "사전에있음": w in lex, "예": vex[w]} for w, n in vf.most_common()]) \
    .to_csv(os.path.join(OUT, "verb_freq.csv"), index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 3 소주제별 동작 비율 (분석 쪽만)
A = D[(D["split"] == "분석") & (D["sub"] > 0)]
rows, units = [], []
for sub, g in A.groupby("sub"):
    n = len(g)
    c = Counter(a for acts in g["actions"] for a in acts)
    for a, k in c.most_common():
        rows.append({"번호": sub, "동작": a, "대화수": k, "비율": round(k / n, 3), "소주제대화": n})
    cand = [a for a, k in c.items() if a != ASK and k / n >= SHARE_MIN and k >= N_MIN]
    if not cand:
        cand = [c.most_common(1)[0][0]]
    for a in sorted(cand, key=lambda a: -c[a]):
        units.append({"번호": sub, "동작": a, "대화수": c[a], "비율": round(c[a] / n, 3)})
S = pd.DataFrame(rows)
U = pd.DataFrame(units)
meta = V.set_index("번호")[["대주제", "중주제", "소주제", "처리"]]
S = S.join(meta, on="번호")
U = U.join(meta, on="번호")
S.to_csv(os.path.join(OUT, "action_share_by_subtopic.csv"), index=False, encoding="utf-8-sig")

# 소주제 없는 대화(토픽 없음)에서도 동작이 잡히는지
N0 = D[(D["sub"] < 0)]
noise_share = Counter(a for acts in N0["actions"] for a in acts)

# ---------------------------------------------------------------- 4 대표 예시 (임베딩 중심)
from sentence_transformers import SentenceTransformer  # noqa: E402
st = SentenceTransformer("jhgan/ko-sroberta-multitask")
import hashlib  # noqa: E402
_key = hashlib.md5(chr(10).join(D["text"]).encode("utf-8")).hexdigest()[:12]
_cache = os.path.join(OUT, f"emb_{_key}.npy")
if os.path.exists(_cache):
    E = np.load(_cache)
else:
    E = st.encode(D["text"].tolist(), normalize_embeddings=True, show_progress_bar=False, batch_size=64)
    np.save(_cache, E)


def reps(idx, k=3):
    if not len(idx):
        return []
    X = E[idx]
    c = X.mean(0)
    order = np.argsort(-(X @ c))
    out, seen = [], set()
    for o in order:
        t = D.at[idx[o], "text"]
        if t not in seen:
            out.append(t)
            seen.add(t)
        if len(out) == k:
            break
    return out


ex_col = []
for r in U.itertuples():
    idx = A.index[(A["sub"] == r.번호) & A["actions"].map(lambda a: r.동작 in a)].to_numpy()
    ex_col.append(" | ".join(reps(idx)))
U["예시"] = ex_col
U["동작수"] = U.groupby("번호")["동작"].transform("count")
U.to_csv(os.path.join(OUT, "action_units.csv"), index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 5 트리 테스트 과제 후보
M = pd.read_csv(os.path.join(ROOT, "_메뉴", "subtopic_menu_map.csv")).fillna("")
mm = M.set_index("번호")
T = []
H = D[(D["split"] == "떼어둠") & (D["sub"] > 0)]
for sub, g in H.groupby("sub"):
    if sub not in mm.index or meta.at[sub, "처리"] != "은행":
        continue
    for i, t in enumerate(reps(g.index.to_numpy(), k=5)):
        row = D[D["text"] == t].iloc[0]
        T.append({"번호": sub, "대주제": meta.at[sub, "대주제"], "중주제": meta.at[sub, "중주제"], "소주제": meta.at[sub, "소주제"],
                  "후보순서": i + 1, "category": row["category"], "dialog_id": row["dialog_id"], "고객발화": row["text1"] or t, "고객발화_두번째까지": t, "동작": " / ".join(row["actions"]),
                  "정답_길잡이": f"{meta.at[sub, '대주제']} > {meta.at[sub, '중주제']} > {meta.at[sub, '소주제']}",
                  "정답_은행메뉴": mm.at[sub, "메뉴경로"], "메뉴상태": mm.at[sub, "상태"],
                  "떼어둔대화수": len(g)})
T = pd.DataFrame(T)
T.to_csv(os.path.join(TT, "task_pool.csv"), index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 보고서
L = ["# 동작 추출 결과 (2026-11-06)", "",
     "만든 스크립트: `_scripts/action_extract_1106.py`. 방법과 기준은 스크립트 맨 위 설명에 있다.", "",
     f"- 대화 {len(D)}건 중 소주제가 있는 대화 {int((D['sub'] > 0).sum())}건. 이 중 20%({int((H.shape[0]))}건)는 트리 테스트용으로 떼어 두고 나머지로 분석했다.",
     f"- 동작 단위 후보 기준: 소주제 대화 중 비율 {SHARE_MIN:.0%} 이상 + {N_MIN}건 이상. '알아보기(질문)'는 다른 동작이 없을 때만 단위가 된다.",
     f"- 소주제 {U['번호'].nunique()}개 → 동작 단위 후보 {len(U)}개. 동작이 2개 이상인 소주제 {int((U.groupby('번호').size() > 1).sum())}개.",
     "- 아직 '후보'다. 동작마다 가는 메뉴가 같으면 나누지 않는다 (매칭 단계에서 판정).", "",
     "## 전체 동작 분포 (분석 쪽, 한 대화에 여러 동작 가능)", "", "| 동작 | 대화 | 비율 | 토픽 없는 대화에서 |", "|---|---|---|---|"]
allc = Counter(a for acts in A["actions"] for a in acts)
for a in ORDER:
    L.append(f"| {a} | {allc[a]} | {allc[a] / len(A):.0%} | {noise_share[a] / max(len(N0), 1):.0%} |")
L += ["", "## 소주제별 동작 단위 후보", "", "| 번호 | 대주제 | 소주제 | 동작 단위 후보 (비율) | 그 밖의 동작 (10% 이상) | 대표 예시 (첫 단위) |", "|---|---|---|---|---|---|"]
for sub, g in U.groupby("번호", sort=True):
    s = S[S["번호"] == sub]
    others = s[(~s["동작"].isin(g["동작"])) & (s["비율"] >= 0.1)]
    ex = g.iloc[0]["예시"].split(" | ")[0][:50] if g.iloc[0]["예시"] else ""
    L.append(f"| {sub} | {g.iloc[0]['대주제']} | {g.iloc[0]['소주제']} | "
             + ", ".join(f"**{r.동작}** {r.비율:.0%}" for r in g.itertuples()) + " | "
             + ", ".join(f"{r.동작} {r.비율:.0%}" for r in others.itertuples()) + f" | “{ex}” |")
miss = V[~V["번호"].isin(U["번호"])]
L += ["", f"소주제 대화가 없어 동작을 못 뽑은 소주제 {len(miss)}개 (근거 토픽 없음): " + ", ".join(miss["소주제"]), "",
      "## 사전에 없는 자주 나온 동사 (사전 보완 검토용, 상위 30. 하다·되다·문의 같은 가벼운 동사는 뺐다)", "", "| 어간 | 대화 | 예 |", "|---|---|---|"]
LIGHT = {"하", "되", "있", "없", "드리", "알", "대하", "알리", "가", "나오", "나", "문의", "맞", "보", "모르", "오", "말", "가지", "관련", "듣",
         "위하", "통하", "여쭈", "이러", "그러", "어떡하", "어쩌", "않", "주", "싶", "같", "말씀", "질문", "부탁", "생각", "인하", "의하", "관하", "따르"}
for w, n in [(w, n) for w, n in vf.most_common() if w not in lex and w not in LIGHT][:30]:
    L.append(f"| {w} | {n} | {vex[w]} |")
W = A.groupby("sub")["where"].agg(["mean", "sum", "size"]).join(meta, on="sub").sort_values("mean", ascending=False)
L += ["", "## 위치 문의 (못 찾음·어디서) 신호", "",
      f"고객이 첫 두 발화에서 '못 찾겠다 / 어디서 하나 / 메뉴'를 말한 대화: 분석 쪽 {A['where'].mean():.1%} (토픽 없는 대화 {N0['where'].mean():.1%}).",
      "동작이 아니라 별도 표시다. 상담사가 메뉴 위치를 안내한 비율(14%)과 함께 '찾기 어려움'의 근거로 쓴다.", "",
      "| 번호 | 소주제 | 위치 문의 비율 | 건수 |", "|---|---|---|---|"]
for sub, r in W[W["size"] >= 20].head(15).iterrows():
    L.append(f"| {sub} | {r['소주제']} | {r['mean']:.0%} | {int(r['sum'])} |")
open(os.path.join(OUT, "동작추출_결과.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

# 확인 표본: 대표 동작별 층화 (분석 쪽, 소주제 있는 대화). 사람이 '맞음/틀림/일부'만 고른다
# 1차(2026-11-06, 100건, action_check_sample.csv)는 사전 v2 를 만드는 데 썼으므로(개발용) 덮어쓰지 않는다.
# 2차(2026-11-07)는 사전 v2 로 잡은 동작에서 1차 대화를 빼고 동작별 5건 = 70건 (보고용 정확도).
ROUND, PER = "2차", 5
r1 = pd.read_csv(os.path.join(OUT, "action_check_sample.csv"), dtype=str)
used = set(zip(r1["category"], r1["dialog_id"]))
rs = np.random.default_rng(SEED + 2)
pick = []
for a in ORDER:
    idx = np.array([i for i in A.index[A["primary"] == a] if (A.at[i, "category"], A.at[i, "dialog_id"]) not in used])
    pick += list(rs.choice(idx, size=min(PER, len(idx)), replace=False))
CK = D.loc[pick, ["category", "dialog_id", "sub", "text", "primary", "actions"]].copy()
CK["소주제"] = CK["sub"].map(meta["소주제"])
CK["잡힌동작"] = CK["actions"].map(" / ".join)
CK = CK.rename(columns={"text": "고객발화", "primary": "대표동작"}).drop(columns=["actions"])
CK = CK.sample(frac=1, random_state=SEED).reset_index(drop=True)
CK.insert(0, "순번", range(1, len(CK) + 1))
CK["판정(맞음/틀림/일부)"] = ""
CK["맞는 동작(틀림·일부일 때)"] = ""
CK["메모"] = ""
_ck = os.path.join(OUT, f"action_check_sample_{ROUND}.csv")
if not os.path.exists(_ck):                         # 이미 사람이 판정한 표본은 덮어쓰지 않는다
    CK.to_csv(_ck, index=False, encoding="utf-8-sig")
print("동작 단위 후보", len(U), "| 소주제", U["번호"].nunique(), "| 과제 후보", len(T), "(소주제", T["번호"].nunique() if len(T) else 0, ")")
