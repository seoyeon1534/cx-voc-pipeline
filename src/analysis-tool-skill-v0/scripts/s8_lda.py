"""8단계: LDA (tomotopy 깁스 샘플링, LDA_실습 노트북 방식).

흐름
  1) K 격자(시드 3개)로 적합 → 시드 안정성으로 K 선택
  2) 선택한 K 주변 ±refine 을 다시 적합 → K 확정
  3) 확정 K 를 시드 final-seeds 개로 적합 → 안정성 최종 확인
  4) 플라시보 검정 (단어를 문서 사이에서 섞은 자료)
  5) (선택) BERTopic 결과와 같은 대화에서 비교

K 선택 기준 (잠정): 세 시드 모두에서 짝지은 토픽의 코사인이 0.8 이상인 토픽 수가 가장 많은 K,
같으면 ARI 평균이 큰 K. 노트북은 K 를 정하는 기준을 주지 않으므로 이 규칙은 우리가 정한 것이다.

산출물 (out_dir):
  lda_grid.csv        K·시드별 안정성 지표 (단계 표시 포함)
  lda_topics.csv      확정 K 의 토픽 표 (상위 단어, 평균 θ, 안정 여부, 무작위 원문 5건)
  lda_dialog_topics.csv  대화별 가장 큰 토픽과 θ
  lda_summary.md      요약
  lda_meta.json      설정 기록
  compare.json        (--bertopic-dir 지정 시) BERTopic 과의 비교
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tomotopy as tp
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import common as C
from s2_explore import MASK_RE, STOP, build_kiwi

# 노트북 STOP_WORDS (리뷰용 불용어) 와 우리 파이프라인 STOP 을 합쳐 쓴다
NOTEBOOK_STOP = ["하다", "되다", "있다", "것", "수", "같다", "않다", "없다", "이다", "보다", "주다", "오다", "나다", "들다",
                 "쓰다", "사다", "때", "거", "좀", "번", "개"]
STOP_ALL = set(STOP) | set(NOTEBOOK_STOP)
N_TAGS, P_TAGS, X_TAGS = ("NNG", "NNP"), ("VV", "VA"), ("XR",)
MATCH_THR = 0.8


def tokenize(kiwi, texts):
    """명사·어근은 그대로, 동사·형용사는 '-R'·'-I' 같은 활용 표지를 떼고 기본형(…다)으로 쓴다.
    s2_explore.py 는 활용 표지가 붙은 동사를 빼므로, 여기서는 앞부분만 비교한다 (노트북 장면 1 [선택])."""
    out = []
    for res in kiwi.tokenize(texts):
        toks = []
        for t in res:
            tag, form = t.tag.split("-")[0], t.form
            if len(form) < 2 or MASK_RE.search(form):
                continue
            if tag in N_TAGS + X_TAGS and form not in STOP_ALL:
                toks.append(form)
            elif tag in P_TAGS and form + "다" not in STOP_ALL:
                toks.append(form + "다")
        out.append(toks)
    return out


def make_vocab(word_lists, min_df, max_df):
    vec = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=min_df, max_df=max_df)
    vec.fit([" ".join(ws) for ws in word_lists])
    vocab = list(vec.get_feature_names_out())
    keep = set(vocab)
    return vocab, [[w for w in ws if w in keep] for ws in word_lists]


def fit(docs, k, seed, iters, workers):
    mdl = tp.LDAModel(k=k, alpha=1 / k, eta=1 / k, seed=seed)
    idx = []
    for i, ws in enumerate(docs):
        if ws:  # 단어가 남지 않은 문서는 넣지 않고 θ 를 1/K 로 둔다
            mdl.add_doc(ws)
            idx.append(i)
    mdl.train(iters, workers=workers)
    return mdl, np.array(idx)


def extract(mdl, idx, vocab, n_docs, k):
    vi = {w: i for i, w in enumerate(vocab)}
    phi = np.zeros((k, len(vocab)))
    cols = [vi[w] for w in mdl.used_vocabs]
    phi[:, cols] = np.array([mdl.get_topic_word_dist(t) for t in range(k)])
    theta = np.full((n_docs, k), 1.0 / k)
    for j, doc in zip(idx, mdl.docs):
        theta[j] = doc.get_topic_dist()
    mask = np.zeros(n_docs, dtype=bool)
    mask[idx] = True
    return {"phi": phi, "theta": theta, "mask": mask}


def align(phi_a, phi_b):
    """헝가리안 방법: 토픽을 일대일로 맞췄을 때 코사인 합이 가장 큰 짝. 반환: 짝 인덱스, 짝별 코사인"""
    na = phi_a / np.linalg.norm(phi_a, axis=1, keepdims=True)
    nb = phi_b / np.linalg.norm(phi_b, axis=1, keepdims=True)
    sim = na @ nb.T
    r, c = linear_sum_assignment(-sim)
    return c, sim[r, c]


def stability(runs):
    if len(runs) < 2:
        raise SystemExit("안정성은 시드가 2개 이상이어야 합니다 (--seeds, --final-seeds 확인)")
    ref = runs[0]
    k = ref["phi"].shape[0]
    cos_min = np.ones(k)
    aris = []
    lab0 = ref["theta"].argmax(1)[ref["mask"]]
    for run in runs[1:]:
        _, cos = align(ref["phi"], run["phi"])
        cos_min = np.minimum(cos_min, cos)
        lab = run["theta"].argmax(1)[ref["mask"]]
        aris.append(adjusted_rand_score(lab0, lab))
    return {"ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris)),
            "stable_count": int((cos_min >= MATCH_THR).sum()), "mean_mincos": float(cos_min.mean()),
            "cos_min": cos_min}


def pick_k(rows):
    best = max(rows, key=lambda r: (r["stable_count"], r["ari_mean"]))
    return best["K"]


def top_words(phi, vocab, n=10):
    return [" ".join(vocab[i] for i in np.argsort(p)[::-1][:n]) for p in phi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dialogs-dir", required=True, help="dialogs.csv · utterances.csv 가 있는 폴더 (1단계 산출물)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--text", default="first2_customer", choices=["first2_customer", "customer_text"])
    ap.add_argument("--grid", default="10,20,30,40")
    ap.add_argument("--refine", type=int, default=5, help="선택한 K 의 ±값")
    ap.add_argument("--seeds", type=int, default=3, help="격자·재탐색 단계의 시드 수")
    ap.add_argument("--final-seeds", type=int, default=5)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--max-df", type=float, default=0.2)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bertopic-dir", default="", help="BERTopic 산출물 폴더 (dialog_topics.csv). 지정하면 비교")
    a = ap.parse_args()
    C.setup_stdout()
    os.makedirs(a.out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(a.dialogs_dir, "dialogs.csv"), dtype=str).fillna("")
    text = df[a.text].where(df[a.text] != "", df["customer_text"]).tolist()
    kiwi, added = build_kiwi(os.path.join(a.dialogs_dir, "utterances.csv"))
    toks = tokenize(kiwi, text)
    vocab, docs = make_vocab(toks, a.min_df, a.max_df)
    n = len(docs)
    print(f"[s8] docs={n} vocab={len(vocab)} userwords={added} text={a.text}")

    cache = {}

    def run(k, seed):
        if (k, seed) not in cache:
            mdl, idx = fit(docs, k, seed, a.iters, a.workers)
            cache[(k, seed)] = extract(mdl, idx, vocab, n, k)
            print(f"[s8] fit K={k} seed={seed}")
        return cache[(k, seed)]

    grid_rows = []

    def evaluate(k, stage, seeds):
        runs = [run(k, s) for s in seeds]
        st = stability(runs)
        row = {"단계": stage, "K": k, "시드 수": len(seeds), "ARI 평균": round(st["ari_mean"], 3),
               "ARI 최솟값": round(st["ari_min"], 3), "안정 토픽 수": st["stable_count"],
               "토픽별 최소 코사인 평균": round(st["mean_mincos"], 3)}
        grid_rows.append(row)
        return row

    # 1) 격자
    grid = [int(x) for x in a.grid.split(",")]
    stage1 = [evaluate(k, "격자", range(a.seeds)) for k in grid]
    k1 = pick_k([{"K": r["K"], "stable_count": r["안정 토픽 수"], "ari_mean": r["ARI 평균"]} for r in stage1])

    # 2) 선택 K ±refine 재탐색
    cands = sorted({k for k in (k1 - a.refine, k1, k1 + a.refine) if k >= 2})
    stage2 = [evaluate(k, "재탐색", range(a.seeds)) for k in cands if k not in grid]
    rows2 = [r for r in stage1 + stage2 if r["K"] in cands]
    k2 = pick_k([{"K": r["K"], "stable_count": r["안정 토픽 수"], "ari_mean": r["ARI 평균"]} for r in rows2])

    # 3) 확정 K 를 시드 final-seeds 개로
    final_runs = [run(k2, s) for s in range(a.final_seeds)]
    fst = stability(final_runs)
    ref = final_runs[0]

    # 4) 플라시보: 단어를 문서 사이에서 무작위로 다시 배정 (문서 길이는 유지)
    pool = np.array([w for d in docs for w in d])
    np.random.default_rng(0).shuffle(pool)
    cuts = np.cumsum([len(d) for d in docs])[:-1]
    shuffled = [list(x) for x in np.split(pool, cuts)]
    pl_runs = []
    for s in range(a.seeds):
        mdl, idx = fit(shuffled, k2, s, a.iters, a.workers)
        pl_runs.append(extract(mdl, idx, vocab, n, k2))
    pst = stability(pl_runs)

    # 토픽 표
    rng = np.random.default_rng(0)
    phi, theta, mask = ref["phi"], ref["theta"], ref["mask"]
    tw = top_words(phi, vocab)
    topics = []
    for t in range(k2):
        big = np.flatnonzero(mask & (theta[:, t] > 0.5))
        pick = rng.choice(big, size=min(5, len(big)), replace=False) if len(big) else []
        topics.append({
            "topic": t, "상위 단어 10개": tw[t],
            "평균 θ": round(float(theta[mask, t].mean()), 3),
            "가장 큰 토픽인 대화 수": int((theta[mask].argmax(1) == t).sum()),
            "θ 0.5 이상 대화 수": int(len(big)),
            "시드 최소 코사인": round(float(fst["cos_min"][t]), 3),
            "안정 여부(≥0.8)": "예" if fst["cos_min"][t] >= MATCH_THR else "아니요",
            "무작위 원문 5건 (θ≥0.5)": " | ".join(text[int(i)] for i in pick),
        })
    pd.DataFrame(topics).to_csv(os.path.join(a.out_dir, "lda_topics.csv"), index=False, encoding="utf-8-sig")
    dom = np.where(mask, theta.argmax(1), -1)
    pd.DataFrame({"dialog_id": df["dialog_id"], "lda_topic": dom,
                  "lda_theta_max": np.round(theta.max(1), 3)}).to_csv(
        os.path.join(a.out_dir, "lda_dialog_topics.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(grid_rows).to_csv(os.path.join(a.out_dir, "lda_grid.csv"), index=False, encoding="utf-8-sig")

    meta = {"text": a.text, "docs": n, "vocab": len(vocab), "min_df": a.min_df, "max_df": a.max_df,
            "iters": a.iters, "grid": grid, "refine": a.refine, "K1": int(k1), "K_candidates": cands,
            "K_selected": int(k2), "final_seeds": a.final_seeds, "stable_rule": "안정 토픽 수, 동점은 ARI 평균",
            "match_threshold": MATCH_THR, "placebo_ari": [round(pst["ari_mean"], 3), round(pst["ari_min"], 3)],
            "placebo_stable": pst["stable_count"]}

    compare = None
    if a.bertopic_dir:
        bt = pd.read_csv(os.path.join(a.bertopic_dir, "dialog_topics.csv"), dtype=str)
        m = df[["dialog_id"]].merge(bt[["dialog_id", "topic"]], on="dialog_id", how="left")
        bt_lab = m["topic"].astype(int).to_numpy()
        lda_lab = dom
        nn = bt_lab != -1
        compare = {"ARI(전체)": round(adjusted_rand_score(bt_lab, lda_lab), 3),
                   "NMI(전체)": round(normalized_mutual_info_score(bt_lab, lda_lab), 3),
                   "ARI(BERTopic 이상치 제외)": round(adjusted_rand_score(bt_lab[nn], lda_lab[nn]), 3),
                   "NMI(BERTopic 이상치 제외)": round(normalized_mutual_info_score(bt_lab[nn], lda_lab[nn]), 3),
                   "BERTopic 토픽 수": int(len(set(bt_lab[nn]))), "LDA 토픽 수": int(k2)}
        with open(os.path.join(a.out_dir, "compare.json"), "w", encoding="utf-8") as f:
            json.dump(compare, f, ensure_ascii=False, indent=2)

    with open(os.path.join(a.out_dir, "lda_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(os.path.join(a.out_dir, "lda_summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# LDA 요약 — {a.text}\n\n")
        f.write(f"- 대화 {n}건, 어휘 {len(vocab)}개 (min_df={a.min_df}, max_df={a.max_df}), 반복 {a.iters}회\n")
        f.write(f"- K 격자 {grid} (시드 {a.seeds}개) → 1차 선택 K={k1}\n")
        f.write(f"- ±{a.refine} 재탐색 후보 {cands} → 확정 K={k2}\n")
        f.write(f"- 선택 규칙(잠정): 안정 토픽 수가 가장 많은 K, 동점은 ARI 평균\n\n")
        f.write("## K 격자와 재탐색\n\n")
        g = pd.DataFrame(grid_rows)
        f.write("| " + " | ".join(g.columns) + " |\n|" + "---|" * len(g.columns) + "\n")
        for _, r_ in g.iterrows():
            f.write("| " + " | ".join(str(v) for v in r_.values) + " |\n")
        f.write("\n")
        f.write(f"## 확정 K={k2} (시드 {a.final_seeds}개)\n\n")
        f.write(f"- ARI 평균 {fst['ari_mean']:.3f}, 최솟값 {fst['ari_min']:.3f}, 안정 토픽 {fst['stable_count']}/{k2}\n")
        f.write(f"- 플라시보(단어 재배정): ARI 평균 {pst['ari_mean']:.3f}, 안정 토픽 {pst['stable_count']}/{k2}\n\n")
        if compare:
            f.write("## BERTopic 과 비교 (같은 대화)\n\n")
            for k_, v_ in compare.items():
                f.write(f"- {k_}: {v_}\n")
    print(f"[s8] K1={k1} K2={k2} final ARI={fst['ari_mean']:.3f} stable={fst['stable_count']}/{k2} "
          f"placebo stable={pst['stable_count']} -> {a.out_dir}")


if __name__ == "__main__":
    main()
