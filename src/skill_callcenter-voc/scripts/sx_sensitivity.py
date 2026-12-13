"""검토 단계: 토픽 모델 민감도·신뢰도 실험 (변인을 하나씩 바꿔 결과가 얼마나 달라지는지 잰다).

  run     --scope pooled | <카테고리 이름 일부>  [--factors UMAP.n_neighbors ...] [--no-seeds]
  report  --scope ...

방법
- 기준 설정 = 02.분석/_params/topic_params.json. 변인 목록은 같은 파일의 "실험.변인".
- seed 반복: 기준 설정을 seed 만 바꿔 여러 번 돌린다. 이 실행들끼리의 일치도(ARI)가 '우연에 의한 변동 폭'(seed 바닥)이다.
- OFAT: 변인 하나만 바꾸고 나머지는 기준값. 기준 실행(seed 반복의 첫 seed)과의 일치도를 seed 바닥과 비교한다.
  일치도가 seed 바닥 안이면 그 변인에 '둔감'(결과가 견고), 크게 밑돌면 '민감'(결과가 그 선택에 달려 있음).
- 토픽 번호를 정하는 것은 임베딩·UMAP·HDBSCAN 이다. 단어 변인(min_df 등)은 대표 단어만 바꾸므로 ARI=1 이 정상이고,
  일관성(NPMI)·다양성만 달라진다.
- BERTopic 의 토픽 배정은 UMAP 좌표에 HDBSCAN 을 돌린 라벨과 같으므로, 실험은 UMAP→HDBSCAN 을 직접 돌리고
  대표 단어는 BERTopic 과 같은 식(c-TF-IDF)으로 계산한다 (빠르고 메모리가 적다).

지표
- n_topics, outlier(토픽 -1 비율), max_share(가장 큰 토픽 비율)
- ARI·NMI(기준 실행 대비, -1 포함 전체 대화), ARI_in(둘 다 토픽에 속한 대화만)
- NPMI(대표 단어 10개 쌍의 문서 동시출현 일관성, 토픽 크기 가중 평균, -1~1), diversity(대표 단어 중 겹치지 않는 비율)
- purity_대주제(tree.json 키워드 태그 기준), purity_파일(통합 범위만)

결과는 02.분석/_검토/민감도/<scope>/ 에 쌓인다: runs.csv(실행 1행), labels/<run_id>.npy, manifests/<run_id>.json,
_cache/(임베딩·UMAP·토큰), report.md. 본 산출물(dialog_topics.csv, _사건트리/pooled_*)은 건드리지 않는다.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd

import common as C
import topic_params as TP
from s4t_subtopics import category_dirs, tag_dialogs, tree_path

REVIEW_DIR = os.path.join("_검토", "민감도")
USE = ["dialog_id", "first_customer", "first2_customer", "customer_text"]


# ---------------------------------------------------------------- 입력

def scope_dirs(out_root, scope):
    cats = category_dirs(out_root)
    if scope == "pooled":
        return cats
    key = scope.replace(" ", "").replace("_", "")
    hit = [(n, d) for n, d in cats if key in n.replace("_", "")]
    if len(hit) != 1:
        raise SystemExit(f"--scope '{scope}' 에 맞는 카테고리가 {len(hit)}개: {[n for n, _ in hit]}")
    return hit


def load_scope(out_root, scope):
    dirs = scope_dirs(out_root, scope)
    dfs = []
    for name, d in dirs:
        df = pd.read_csv(os.path.join(d, "dialogs.csv"), dtype=str, usecols=USE).fillna("")
        df["category"] = name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True), dirs


class Cache:
    def __init__(self, root, data_fp):
        # 데이터 지문(3단계 임베딩)별로 캐시를 나눈다. 1~3단계를 다시 돌리면 예전 캐시를 쓰지 않는다
        self.root = os.path.join(root, "_cache", data_fp)
        os.makedirs(self.root, exist_ok=True)

    def path(self, name):
        return os.path.join(self.root, name)


def embeddings(p, base, df, dirs, cache):
    """기준 임베딩 설정이면 3단계 embeddings.npy 를 쓰고, 다르면 새로 계산해 캐시한다."""
    if p["임베딩"] == base["임베딩"]:
        return np.vstack([np.load(os.path.join(d, "embeddings.npy")) for _, d in dirs]).astype(np.float32)
    f = cache.path(f"emb_{TP.section_hash(p, '임베딩')}.npy")
    if os.path.exists(f):
        return np.load(f)
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(p["임베딩"]["model"])
    e = st.encode(TP.docs_from(df, p), batch_size=64, show_progress_bar=False,
                  normalize_embeddings=p["임베딩"]["normalize"]).astype(np.float32)
    np.save(f, e)
    return e


def reduced(p, emb, cache):
    f = cache.path(f"umap_{TP.section_hash(p, '임베딩', 'UMAP')}.npy")
    if os.path.exists(f):
        return np.load(f), True
    r = TP.reduce(emb, p)
    np.save(f, r)
    return r, False


def token_docs(p, df, dirs, cache):
    """대화마다 토큰 목록 (텍스트 종류·단어 설정별 캐시)."""
    f = cache.path(f"tok_{TP.section_hash(p, '임베딩', '단어')}.txt")
    if os.path.exists(f):
        return [l.split() for l in open(f, encoding="utf-8").read().split("\n")]
    tok = TP.tokenizer(p, [os.path.join(d, "utterances.csv") for _, d in dirs])
    toks = [tok(t) for t in TP.docs_from(df, p)]
    open(f, "w", encoding="utf-8").write("\n".join(" ".join(t) for t in toks))
    return toks


# ---------------------------------------------------------------- 지표

def ctfidf_words(labels, toks, min_df, top_n):
    """BERTopic 과 같은 c-TF-IDF: 토픽별로 문서를 합쳐 tf 를 행 정규화하고 log(1 + 평균 단어수 / 단어 빈도)를 곱한다."""
    from sklearn.feature_extraction.text import CountVectorizer
    topics = sorted(t for t in set(labels) if t != -1)
    if not topics:
        return {}, None, None
    joined = [" ".join(w for i in np.where(labels == t)[0] for w in toks[i]) for t in topics]
    cv = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=min_df)
    X = cv.fit_transform(joined).astype(float)
    tf = X.multiply(1 / np.maximum(X.sum(axis=1), 1))
    avg = X.sum() / len(topics)
    idf = np.log(1 + avg / np.maximum(np.asarray(X.sum(axis=0)).ravel(), 1))
    W = tf.multiply(idf).tocsr()
    vocab = cv.get_feature_names_out()
    words = {t: [vocab[j] for j in np.argsort(-W[k].toarray().ravel())[:top_n] if W[k, j] > 0]
             for k, t in enumerate(topics)}
    return words, vocab, cv


def npmi(words, labels, toks):
    """대표 단어 쌍의 문서 동시출현 NPMI (토픽 크기 가중 평균)."""
    vocab = sorted({w for ws in words.values() for w in ws})
    if not vocab:
        return np.nan
    idx = {w: i for i, w in enumerate(vocab)}
    from scipy.sparse import lil_matrix
    D = lil_matrix((len(toks), len(vocab)), dtype=np.float32)   # int8 이면 동시출현 수가 넘친다
    for r, t in enumerate(toks):
        for w in set(t):
            if w in idx:
                D[r, idx[w]] = 1
    D = D.tocsc()
    N = D.shape[0]
    df_ = np.asarray(D.sum(axis=0)).ravel()
    co = (D.T @ D).toarray()
    sizes, scores = [], []
    for t, ws in words.items():
        vals = []
        for a, b in itertools.combinations([idx[w] for w in ws], 2):
            pij = co[a, b] / N
            if pij == 0:
                vals.append(-1.0)
                continue
            pi, pj = df_[a] / N, df_[b] / N
            vals.append(np.log(pij / (pi * pj)) / -np.log(pij))
        if vals:
            scores.append(np.mean(vals))
            sizes.append(int((labels == t).sum()))
    return float(np.average(scores, weights=sizes)) if scores else np.nan


def purity(labels, tags):
    s = pd.DataFrame({"t": labels, "g": tags})
    s = s[(s.t != -1) & (s.g != "") & ~s.g.str.startswith("(")]
    if s.empty:
        return np.nan
    top = s.groupby("t")["g"].agg(lambda x: x.value_counts().iloc[0])
    return float(top.sum() / len(s))


def metrics(labels, base_labels, words, toks, tags, files, top_n):
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
    lab = np.asarray(labels)
    m = {"n_topics": int(len(set(lab)) - (-1 in lab)), "outlier": round(float(np.mean(lab == -1)), 4)}
    vc = pd.Series(lab[lab != -1]).value_counts()
    m["max_share"] = round(float(vc.iloc[0] / len(lab)), 4) if len(vc) else np.nan
    if base_labels is not None:
        b = np.asarray(base_labels)
        m["ARI"] = round(float(ari(b, lab)), 4)
        m["NMI"] = round(float(nmi(b, lab)), 4)
        both = (b != -1) & (lab != -1)
        m["ARI_in"] = round(float(ari(b[both], lab[both])), 4) if both.sum() > 1 else np.nan
    m["NPMI"] = round(npmi(words, lab, toks), 4)
    allw = [w for ws in words.values() for w in ws]
    m["diversity"] = round(len(set(allw)) / max(len(allw), 1), 4)
    m["purity_대주제"] = round(purity(lab, tags), 4)
    m["purity_파일"] = round(purity(lab, files), 4) if len(set(files)) > 1 else np.nan
    return m


# ---------------------------------------------------------------- 실행

def run_one(p, base, ctx, factor, value, seed):
    t0 = time.time()
    df, dirs, cache, out = ctx["df"], ctx["dirs"], ctx["cache"], ctx["out"]
    emb = embeddings(p, base, df, dirs, cache)
    red, umap_reused = reduced(p, emb, cache)
    mcs = TP.min_cluster_size(p, len(df), pooled=ctx["pooled"])
    labels = TP.cluster(red, p, mcs)
    toks = token_docs(p, df, dirs, cache)
    words, _, _ = ctfidf_words(labels, toks, int(p["단어"]["min_df"]), int(p["단어"]["top_n"]))
    run_id = f"{factor or 'base'}={value}|seed={seed}".replace("/", "_")
    fid = TP.section_hash(p, "임베딩", "UMAP", "HDBSCAN", "단어") + f"_s{seed}"
    np.save(os.path.join(out, "labels", f"{fid}.npy"), labels)
    m = metrics(labels, ctx.get("base_labels"), words, toks, ctx["tags"], ctx["files"], int(p["단어"]["top_n"]))
    row = {"run_id": run_id, "file_id": fid, "factor": factor or "(기준)", "value": json.dumps(value, ensure_ascii=False),
           "seed": seed, "min_cluster_size": mcs, **m, "seconds": round(time.time() - t0, 1), "umap_reused": umap_reused}
    TP.write_manifest(os.path.join(out, "manifests", f"{fid}.json"), "sx_sensitivity", p, scope=ctx["scope"],
                      factor=factor, value=value, n_dialogs=len(df), metrics=m,
                      sample_words={str(k): v for k, v in list(words.items())[:5]})
    print(f"[sx] {run_id:<45} topics={m['n_topics']:>4} outlier={m['outlier']:.2f} "
          f"ARI={m.get('ARI', float('nan')):.3f} NPMI={m['NPMI']:.3f} ({row['seconds']}s)")
    return row, labels


def cmd_run(a):
    base = TP.load(a.out_root, a.params)
    out = os.path.join(a.out_root, REVIEW_DIR, a.scope.replace(" ", "_"))
    for sub in ("labels", "manifests"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    df, dirs = load_scope(a.out_root, a.scope)
    tree = json.load(open(tree_path(a.out_root)[1], encoding="utf-8"))
    tags, _ = tag_dialogs(TP.docs_from(df, base), tree)
    fp = TP.emb_fingerprint(np.vstack([np.load(os.path.join(d, "embeddings.npy")) for _, d in dirs]))
    ctx = {"df": df, "dirs": dirs, "cache": Cache(out, fp), "out": out, "scope": a.scope, "pooled": a.scope == "pooled",
           "tags": np.array(tags), "files": df["category"].values}
    exp = base["실험"]
    seeds = exp["seed_반복"] if not a.no_seeds else exp["seed_반복"][:1]
    rows = []
    path = os.path.join(out, "runs.csv")
    old = pd.read_csv(path) if os.path.exists(path) and not a.fresh else pd.DataFrame()
    if a.factors and not old.empty:                       # 다시 돌리는 변인의 이전 결과는 버린다 (설정 키가 바뀌어 file_id 가 달라져도 남지 않게)
        old = old[~old["factor"].isin(a.factors)]

    def save():
        # 실행 1건마다 저장한다 (몇 시간짜리 실행이 중간에 멈춰도 그때까지 결과가 남도록)
        res = pd.DataFrame(rows)
        if not old.empty:
            res = pd.concat([old[~old["file_id"].isin(res.get("file_id", []))], res], ignore_index=True)
        res.to_csv(path, index=False, encoding="utf-8-sig")

    def attempt(p, factor, value, seed):
        try:
            return run_one(p, base, ctx, factor, value, seed)
        except Exception as e:                            # 예: 임베딩 모델 다운로드 실패. 기록만 남기고 다음 변인으로
            print(f"[sx] 실패 {factor}={value}: {type(e).__name__}: {e}")
            return {"run_id": f"{factor}={value}|seed={seed}", "file_id": f"error_{factor}_{value}",
                    "factor": factor or "(기준)", "value": json.dumps(value, ensure_ascii=False), "seed": seed,
                    "error": f"{type(e).__name__}: {str(e)[:200]}"}, None

    # 1) 기준 + seed 반복
    for i, s in enumerate(seeds):
        p = TP.with_value(base, "UMAP.seed", s)
        row, lab = attempt(p, None, base["UMAP"]["seed"] if i == 0 else s, s)
        if i == 0:
            if lab is None:
                raise SystemExit("기준 실행이 실패했습니다. 위 오류를 확인하세요.")
            ctx["base_labels"] = lab
            row["ARI"], row["NMI"], row["ARI_in"] = 1.0, 1.0, 1.0
        rows.append(row)
        save()

    # 2) OFAT
    factors = a.factors or list(exp["변인"])
    for f in factors:
        for v in exp["변인"][f]:
            key = f
            if ctx["pooled"] and f == "HDBSCAN.min_cluster_size":
                key = "HDBSCAN.pooled_min_cluster_size"     # 통합 범위는 pooled_min_cluster_size 를 쓴다 (2026-11-07 고침: 전에는 바뀌지 않았음)
            if v == TP.get(base, key):
                continue                                   # 기준값은 1)에서 이미 돌림
            row, _ = attempt(TP.with_value(base, key, v), f, v, base["UMAP"]["seed"])
            rows.append(row)
            save()

    seed_floor(out, seeds)
    write_report(out, a.scope, base)
    print(f"[sx] {len(rows)} runs -> {out}")


def seed_floor(out, seeds):
    """seed 반복 실행끼리의 쌍별 ARI → seed_floor.json"""
    from sklearn.metrics import adjusted_rand_score as ari
    res = pd.read_csv(os.path.join(out, "runs.csv"))
    sr = res[res["factor"] == "(기준)"]
    if "error" in sr:
        sr = sr[sr["error"].isna()]
    labs = {r.seed: np.load(os.path.join(out, "labels", f"{r.file_id}.npy")) for r in sr.itertuples()}
    pairs = [ari(labs[x], labs[y]) for x, y in itertools.combinations(sorted(labs), 2)]
    fl = {"seeds": sorted(int(s) for s in labs), "pairwise_ARI": [round(x, 4) for x in pairs],
          "mean": round(float(np.mean(pairs)), 4) if pairs else None,
          "sd": round(float(np.std(pairs)), 4) if pairs else None,
          "min": round(float(np.min(pairs)), 4) if pairs else None,
          "n_topics": sr["n_topics"].tolist(), "outlier": sr["outlier"].tolist()}
    json.dump(fl, open(os.path.join(out, "seed_floor.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return fl


def verdict(ari_v, fl, factor):
    if factor.startswith("단어."):
        return "토픽 배정 무관 (이름표만)"
    if not fl or fl.get("mean") is None or pd.isna(ari_v):
        return ""
    lo = fl["mean"] - 2 * (fl["sd"] or 0)
    if ari_v >= lo:
        return "둔감 (seed 변동 안)"
    if ari_v >= 0.5 * fl["mean"]:
        return "다소 민감"
    return "민감"


def write_report(out, scope, base):
    res = pd.read_csv(os.path.join(out, "runs.csv"))
    fl = json.load(open(os.path.join(out, "seed_floor.json"), encoding="utf-8")) if os.path.exists(
        os.path.join(out, "seed_floor.json")) else {}
    cols = ["value", "min_cluster_size", "n_topics", "outlier", "max_share", "ARI", "NMI", "ARI_in", "NPMI",
            "diversity", "purity_대주제", "purity_파일"]
    L = [f"# 토픽 모델 민감도·신뢰도 — {scope}", "",
         "기준 설정은 `_params/topic_params.json`. 변인을 하나씩 바꾸고(OFAT) 나머지는 기준값으로 두었다. "
         "ARI·NMI는 기준 실행(첫 seed)과의 토픽 배정 일치도다 (1 = 완전히 같음, 0 = 우연 수준).", "",
         "## 1. seed 바닥 (같은 설정, seed만 바꿈)", ""]
    if fl:
        L += [f"- seed {fl['seeds']}: 토픽 수 {fl['n_topics']}, 토픽 없음 비율 {fl['outlier']}",
              f"- 쌍별 ARI 평균 {fl['mean']} (표준편차 {fl['sd']}, 최소 {fl['min']})",
              f"- 판정 기준: 변인을 바꾼 실행의 ARI가 {round(fl['mean'] - 2 * (fl['sd'] or 0), 3)} "
              "(평균 − 2×표준편차) 이상이면 '둔감', seed 평균의 절반 이상이면 '다소 민감', 그 아래면 '민감'", ""]
    L += ["## 2. 변인별 결과", ""]
    br = res[(res["factor"] == "(기준)")]
    base_row = br[br["seed"] == base["UMAP"]["seed"]].head(1) if (br["seed"] == base["UMAP"]["seed"]).any() else br.head(1)  # 기준 seed 행
    for f, g in res[res["factor"] != "(기준)"].groupby("factor", sort=False):
        bv = json.dumps(TP.get(base, f), ensure_ascii=False)
        t = pd.concat([base_row.assign(value=bv + " (기준)"), g])
        t["판정"] = [("기준" if i == 0 else verdict(r.ARI, fl, f)) for i, r in enumerate(t.itertuples())]
        L += [f"### {f}", "", "| " + " | ".join(cols + ["판정"]) + " |", "|" + "---|" * (len(cols) + 1)]
        for r in t.itertuples():
            L.append("| " + " | ".join(str(getattr(r, c)) if not (isinstance(getattr(r, c), float) and pd.isna(getattr(r, c)))
                                        else "" for c in cols) + f" | {r.판정} |")
        L.append("")
    L += ["## 3. 지표 읽는 법", "",
          "| 지표 | 뜻 | 좋은 방향 |", "|---|---|---|",
          "| n_topics / outlier | 토픽 수 / 어느 토픽에도 안 들어간 대화 비율 | 해석 가능한 범위 (토픽이 너무 많거나 -1이 너무 많지 않게) |",
          "| max_share | 가장 큰 토픽의 대화 비율 | 너무 크면 한 토픽에 여러 상황이 섞였을 가능성 |",
          "| ARI / NMI | 기준 실행과 토픽 배정 일치도 (-1 포함) | seed 바닥 안이면 견고 |",
          "| ARI_in | 둘 다 토픽에 들어간 대화만 본 일치도 | -1 비율 변화와 군집 모양 변화를 나눠 볼 때 |",
          "| NPMI | 대표 단어끼리 같은 대화에 함께 나오는 정도 (-1~1) | 높을수록 토픽 이름표가 일관됨 |",
          "| diversity | 토픽 대표 단어 중 겹치지 않는 비율 | 높을수록 토픽끼리 구별됨 |",
          "| purity_대주제 | 토픽 안에서 가장 많은 상품군 비율 (키워드 태그) | 높을수록 상품군 나무와 맞음 |",
          "| purity_파일 | 토픽 안에서 가장 많은 파일 비율 (통합 범위만) | 낮을수록 파일을 넘는 상황이 묶임 |", ""]
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def cmd_report(a):
    out = os.path.join(a.out_root, REVIEW_DIR, a.scope.replace(" ", "_"))
    write_report(out, a.scope, TP.load(a.out_root, a.params))
    print(f"[sx] report -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--scope", required=True, help="pooled 또는 카테고리 이름 일부 (예: 잔고)")
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--params", default=None)
    ap.add_argument("--factors", nargs="*", default=None, help="돌릴 변인만 (기본: 실험.변인 전부)")
    ap.add_argument("--no-seeds", action="store_true", help="seed 반복 없이 기준 1번만")
    ap.add_argument("--fresh", action="store_true", help="이전 runs.csv 를 버리고 새로 쓴다")
    a = ap.parse_args()
    C.setup_stdout()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
