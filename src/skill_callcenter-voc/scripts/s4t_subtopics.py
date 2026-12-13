"""4t단계: 4개 카테고리를 합쳐 사건 트리의 소주제(상황) 후보를 찾는다.

  pool        카테고리별 대화·임베딩을 합쳐 BERTopic을 다시 돌린다(통합 토픽). 대화마다 대주제(상품군)·중주제(업무)
              키워드 태그를 붙이고, 토픽마다 파일 구성과 태그 순도를 계산한다.
  review      카테고리 토픽마다 연결된 사건(codebook.json 사건_근거토픽)과 원문 예시를 나란히 보여 주는 검토 시트를 만든다.
              근거 토픽을 상위 단어만 보고 정하면 틀릴 수 있어서 (예: '안 되는' = 청구 거절), 원문으로 확인하는 단계.
  candidates  통합 토픽을 기존 사건 목록(각 codebook.json)과 연결해 소주제 후보표를 만든다.
              연결 근거는 ① 근거토픽 ② 골드 Claude 라벨 ③ 사건명–토픽 중심 임베딩 유사도. Claude가 이 표를 읽고 소주제 초안을 쓴다.

산출물은 out_root/_사건트리/ 에 쌓인다. 나무 설정 tree.json 은 처음에 references/tree_default.json 을 복사하고,
그 뒤로는 덮어쓰지 않는다 (사람이 고치는 파일).
입력: 각 카테고리 폴더의 dialogs.csv, dialog_topics.csv, embeddings.npy, utterances.csv (1·3단계), codebook.json (4a단계).
"""
import argparse
import json
import os
import re
import shutil

import numpy as np
import pandas as pd

import common as C
import topic_params as TP
from s3_topics import DEFAULT_MODEL

TREE_DIR = "_사건트리"
NONE, MULTI = "(없음)", "(복수)"


def tree_path(out_root):
    d = os.path.join(out_root, TREE_DIR)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "tree.json")
    if not os.path.exists(p):
        shutil.copy(os.path.join(C.SKILL_DIR, "references", "tree_default.json"), p)
    return d, p


def category_dirs(out_root):
    """1·3단계 산출물이 있는 카테고리 폴더 (이름 순). '_'로 시작하는 폴더는 뺀다."""
    out = []
    for name in sorted(os.listdir(out_root)):
        d = os.path.join(out_root, name)
        if name.startswith("_") or not os.path.isdir(d):
            continue
        if all(os.path.exists(os.path.join(d, f)) for f in ("dialogs.csv", "dialog_topics.csv", "embeddings.npy")):
            out.append((name, d))
    return out


def tag_one(text, pats):
    """정규식 사전 {이름: 패턴} 중 맞는 것이 하나면 그 이름, 없으면 (없음), 둘 이상이면 (복수)."""
    hit = [k for k, p in pats.items() if p.search(text)]
    return hit[0] if len(hit) == 1 else (NONE if not hit else MULTI)


def tag_dialogs(texts, tree):
    big = {b["name"]: re.compile(b["키워드"]) for b in tree["대주제"]}
    mid = {b["name"]: {m["name"]: re.compile(m["키워드"]) for m in b["중주제"]} for b in tree["대주제"]}
    b_tags = [tag_one(t, big) for t in texts]
    m_tags = [tag_one(t, mid[b]) if b in mid else "" for t, b in zip(texts, b_tags)]
    return b_tags, m_tags


def majority(s):
    """괄호 태그((없음)/(복수)/빈칸)를 뺀 최빈값, 그 순도, 태그된 비율."""
    v = s[(s != "") & ~s.str.startswith("(")]
    if v.empty:
        return "", np.nan, 0.0
    vc = v.value_counts()
    return vc.index[0], round(vc.iloc[0] / len(v), 2), round(len(v) / len(s), 2)


def md_table(df):
    """index 포함 DataFrame → 마크다운 표 (tabulate 없이)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    rows = [[str(i)] + [str(v) for v in r] for i, r in zip(df.index, df.values)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows])


def mix(s, min_share=0.1):
    vc = s.value_counts(normalize=True)
    return " ".join(f"{k} {v:.0%}" for k, v in vc.items() if v >= min_share)


# ---------------------------------------------------------------- pool

def cmd_pool(a):
    tdir, tpath = tree_path(a.out_root)
    tree = json.load(open(tpath, encoding="utf-8"))
    cats = category_dirs(a.out_root)
    if not cats:
        raise SystemExit("1·3단계 산출물이 있는 카테고리 폴더가 없습니다.")

    # 16,000건을 합치므로 긴 텍스트 열(transcript 등)은 읽지 않는다 (메모리)
    use = ["dialog_id", "first_customer", "first2_customer", "customer_text", "intent_norm"]
    dfs, embs = [], []
    for name, d in cats:
        df = pd.read_csv(os.path.join(d, "dialogs.csv"), dtype=str, usecols=use).fillna("")
        df = df.merge(pd.read_csv(os.path.join(d, "dialog_topics.csv"), dtype=str).fillna(""), on="dialog_id", how="left")
        df["category"] = name
        df["dup_group"] = name + ":" + df["dup_group"]
        dfs.append(df)
        embs.append(np.load(os.path.join(d, "embeddings.npy")))
        assert len(df) == len(embs[-1]), (name, "dialogs.csv 와 embeddings.npy 행 수가 다릅니다 (3단계를 다시 돌리세요)")
    df = pd.concat(dfs, ignore_index=True)
    emb = np.vstack(embs).astype(np.float32)
    p = TP.load(a.out_root, a.params)
    docs = TP.docs_from(df, p)
    df["대주제"], df["중주제"] = tag_dialogs(docs, tree)

    # ③ UMAP 은 BERTopic(→ torch)을 불러오기 전에 먼저 돌린다 (16,000건이면 torch 가 올라온 뒤 메모리가 모자랄 수 있음).
    # seed 를 고정해도 실행마다 조금 달라질 수 있어 (토픽 109~118개), 결과를 UMAP 설정 해시별로 캐시한다. 새로 계산: --refit-umap
    ids = (df["category"] + ":" + df["dialog_id"]).tolist()
    reduced, umap_file, reused = TP.reduce_cached(
        emb, p, tdir, "pooled", ids, refit=a.refit_umap,
        legacy=(os.path.join(tdir, "pooled_umap5.npy"), os.path.join(tdir, "pooled_umap5_ids.csv")))
    if reused:
        print(f"[s4t pool] 저장된 UMAP 결과 재사용 ({os.path.basename(umap_file)})")

    # ④~⑦ HDBSCAN → kiwi 토큰화 → CountVectorizer → c-TF-IDF
    mcs = TP.min_cluster_size(p, len(df), pooled=True)
    tok = TP.tokenizer(p, [os.path.join(d, "utterances.csv") for _, d in cats])
    topics, tm = TP.fit_bertopic(docs, reduced, p, mcs, tok)
    df["ptopic"] = topics
    TP.write_manifest(os.path.join(tdir, "pool_manifest.json"), "s4t pool", p,
                      n_dialogs=len(df), categories=[n for n, _ in cats], min_cluster_size=mcs,
                      embeddings="카테고리별 3단계 embeddings.npy 를 이어 붙임", umap_cache=os.path.basename(umap_file),
                      umap_reused=reused, n_topics=int(len(set(topics)) - (-1 in topics)),
                      outlier_rate=round(float(np.mean(np.array(topics) == -1)), 4))

    rows, cents = [], []
    for t, sub in df.groupby("ptopic"):
        if t == -1:
            continue
        b, bp, bc = majority(sub["대주제"])
        m, mp, mc = majority(sub.loc[sub["대주제"] == b, "중주제"]) if b else ("", np.nan, 0.0)
        fv = sub["category"].value_counts(normalize=True)
        c = emb[sub.index].mean(axis=0)
        c = c / np.linalg.norm(c)
        cents.append(c)
        # 대표 예시: 토픽 중심에 가장 가까운 대화 (파일 순서대로 앞에서 고르면 대표성이 없고, 섞인 토픽에서 엉뚱한 예시가 나온다)
        uniq = sub[(sub["dup_rep"] == "1") & (sub["first2_customer"] != "")]
        rep = uniq.loc[uniq.index[np.argsort(-(emb[uniq.index] @ c))]]
        examples = rep.drop_duplicates("first2_customer")["first2_customer"].head(5).str.slice(0, 90)
        rows.append({
            "ptopic": t, "n_dialogs": len(sub), "n_unique": int(sub["dup_rep"].astype(int).sum()),
            "파일구성": mix(sub["category"]), "파일순도": round(fv.iloc[0], 2), "주파일": fv.index[0],
            "대주제": b, "대주제순도": bp, "대주제태그율": bc, "중주제": m, "중주제순도": mp, "중주제태그율": mc,
            "기존토픽": mix(sub["category"] + ":" + sub["topic"].astype(str), 0.15),
            "top_words": ", ".join(w for w, _ in (tm.get_topic(t) or [])[:8]),
            "top_intents": ", ".join(f"{k}({v})" for k, v in sub["intent_norm"].value_counts().head(3).items()),
            "examples": " | ".join(examples),
        })
    info = pd.DataFrame(rows).sort_values("n_dialogs", ascending=False)
    info.to_csv(os.path.join(tdir, "pooled_topic_info.csv"), index=False, encoding="utf-8-sig")
    np.save(os.path.join(tdir, "pooled_centroids.npy"), np.array(cents))
    pd.Series(sorted(info["ptopic"])).to_csv(os.path.join(tdir, "pooled_centroids_index.csv"), index=False, header=["ptopic"])
    df[["dialog_id", "category", "topic", "ptopic", "dup_rep", "대주제", "중주제"]].to_csv(
        os.path.join(tdir, "pooled_dialogs.csv"), index=False, encoding="utf-8-sig")
    write_pool_summary(tdir, df, info, p, mcs, cats)
    print(f"[s4t pool] n={len(df)} topics={len(info)} outlier={(df['ptopic'] == -1).mean():.0%} -> {tdir}")


def write_pool_summary(tdir, df, info, p, mcs, cats):
    w = lambda col: (info[col].fillna(0) * info["n_dialogs"]).sum() / info["n_dialogs"].sum()
    in_topic = df[df["ptopic"] != -1]
    L = ["# 4t-1 통합 토픽 요약", "",
         f"- 입력: {', '.join(f'{n} {len(df[df.category == n])}건' for n, _ in cats)} → 합계 {len(df)}건",
         f"- 매개변수: `_params/topic_params.json` (실행 기록 `pool_manifest.json`). UMAP n_neighbors={p['UMAP']['n_neighbors']}, "
         f"n_components={p['UMAP']['n_components']}, seed={p['UMAP']['seed']} / HDBSCAN min_cluster_size={mcs}, "
         f"{p['HDBSCAN']['cluster_selection_method']} / 텍스트 {p['임베딩']['text']}, 임베딩은 3단계 embeddings.npy 재사용",
         f"- 통합 토픽 {len(info)}개, 토픽 없음(-1) {(df['ptopic'] == -1).sum()}건 ({(df['ptopic'] == -1).mean():.0%})", "",
         "## 검증 1. 토픽이 무엇을 기준으로 묶였나 (대화 수 가중 순도)", "",
         "| 기준 | 순도 | 뜻 |", "|---|---|---|",
         f"| 파일(카테고리) | {w('파일순도'):.2f} | 토픽 안 대화가 한 파일에서 온 비율 |",
         f"| 대주제(상품군) | {w('대주제순도'):.2f} | 상품군 태그가 붙은 대화 중 최빈 상품군 비율 |",
         f"| 중주제(업무) | {w('중주제순도'):.2f} | 최빈 상품군 안에서 최빈 업무 비율 |", "",
         "대주제 순도가 파일 순도보다 높으면 '상품군 → 업무 → 상황' 나무가 데이터 구조와 맞는다는 근거다.", "",
         f"- 파일 순도 0.8 미만 토픽: {(info['파일순도'] < 0.8).sum()}개, 그 토픽에 속한 대화 비율 "
         f"{info.loc[info['파일순도'] < 0.8, 'n_dialogs'].sum() / len(in_topic):.0%} (같은 상황이 여러 파일에 나뉘어 있음)", "",
         "## 검증 2. 키워드 태그가 얼마나 붙었나", "",
         "대주제 태그 (행: 태그, 열: 파일, 대화 수)", "",
         md_table(pd.crosstab(df["대주제"], df["category"])), "",
         "- (없음): 상품 단어가 없는 대화. (복수): 상품 단어가 둘 이상. 둘 다 토픽 순도 계산에서 빠진다.",
         "- 키워드는 `tree.json`에서 고친다. 고친 뒤 `pool`을 다시 돌리면 태그와 순도가 바뀐다 (토픽 자체는 seed가 같으면 그대로).", "",
         "## 검증 3. 여러 파일에 걸친 토픽 (파일 순도 < 0.7)", "",
         "| 토픽 | 대화 | 파일 구성 | 대주제(순도) | 중주제(순도) | 상위 단어 | 예시 |", "|---|---|---|---|---|---|---|"]
    for _, r in info[info["파일순도"] < 0.7].iterrows():
        L.append(f"| {r.ptopic} | {r.n_dialogs} | {r.파일구성} | {r.대주제}({r.대주제순도}) | {r.중주제}({r.중주제순도}) | "
                 f"{', '.join(r.top_words.split(', ')[:5])} | {' / '.join(r.examples.split(' | ')[:2])} |")
    L += ["", "## 전체 통합 토픽", "", "| 토픽 | 대화 | 고유 | 파일 구성 | 대주제(순도) | 중주제(순도) | 상위 단어 | 예시 |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in info.iterrows():
        L.append(f"| {r.ptopic} | {r.n_dialogs} | {r.n_unique} | {r.파일구성} | {r.대주제}({r.대주제순도}) | {r.중주제}({r.중주제순도}) | "
                 f"{', '.join(r.top_words.split(', ')[:6])} | {' / '.join(r.examples.split(' | ')[:2])} |")
    open(os.path.join(tdir, "s4t_pool_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- review

def cmd_review(a):
    """카테고리 토픽 1행씩: 연결 사건, 상위 단어, 무작위 원문 예시 → case_topic_review.md / .csv"""
    tdir, _ = tree_path(a.out_root)
    rows = []
    for name, d in category_dirs(a.out_root):
        cbp = os.path.join(d, "codebook.json")
        ev = json.load(open(cbp, encoding="utf-8")).get("사건_근거토픽", {}) if os.path.exists(cbp) else {}
        owner = {str(t): c for c, ts in ev.items() for t in ts}
        df = C.load_dialogs(d)
        # 예시는 첫 두 발화가 아니라 고객 발화 앞쪽 a.turns 개를 ' / '로 잇는다. 앞말 뒤에 실제 용건이 오는 대화가 있어서
        # 두 발화만 보면 잘못 판정할 수 있다 (사고 토픽 24: '은행 맞게 걸었나요' 잡담을 보이스피싱으로 오판)
        u = pd.read_csv(os.path.join(d, "utterances.csv"), dtype=str).fillna("")
        txt = u["정제발화"] if "정제발화" in u else u["발화"]
        u = u.assign(t=txt, n=pd.to_numeric(u["문장번호"], errors="coerce"))
        u = u[(u["화자"] == "고객") & (u["노이즈"] != "1") & (u["t"] != "")].sort_values(["dialog_id", "n"])
        ctx = u.groupby("dialog_id")["t"].apply(lambda s: " / ".join(s.head(a.turns)))
        info = pd.read_csv(os.path.join(d, "topic_info.csv"), dtype=str).fillna("")
        for _, t in info.iterrows():
            sub = df[(df["topic"] == t["topic"]) & (df["dup_rep"] == "1")]
            ex = sub["dialog_id"].sample(min(a.n_examples, len(sub)), random_state=a.seed).map(ctx).fillna("").str.slice(0, 160)
            rows.append({"category": name, "topic": int(t["topic"]), "n_dialogs": int(t["n_dialogs"]),
                         "연결사건": owner.get(t["topic"], ""), "top_words": t["top_words"],
                         "top_intents": t["top_intents"], "examples": " | ".join(ex), "판정": "", "수정사건": "", "메모": ""})
    rv = pd.DataFrame(rows).sort_values(["category", "topic"])
    rv.to_csv(os.path.join(tdir, "case_topic_review.csv"), index=False, encoding="utf-8-sig")
    L = ["# 근거 토픽 검토 시트", "",
         "카테고리 토픽마다 연결된 사건(`codebook.json`의 `사건_근거토픽`)과 무작위 원문 예시"
         f"(고객 발화 앞쪽 {a.turns}개를 ' / '로 이음, 앞말 정제 후, 중복 대표만, {a.n_examples}건, seed={a.seed})를 나란히 보여 준다. ",
         "예시를 읽고 연결이 맞는지 판정한다. 판정은 `case_topic_review.csv`의 판정·수정사건·메모 칸에 적거나, "
         "결정을 `_scripts/`의 근거토픽 스크립트에 반영한 뒤 `candidates`를 다시 돌린다.", ""]
    for cat, g in rv.groupby("category"):
        L += [f"## {cat} (토픽 {len(g)}개, 연결된 토픽 {(g['연결사건'] != '').sum()}개)", ""]
        for _, r in g.iterrows():
            L.append(f"### 토픽 {r.topic} ({r.n_dialogs}건) → {r.연결사건 or '(연결 없음)'}")
            L.append(f"- 상위 단어: {r.top_words}")
            L.append(f"- 상위 의도: {r.top_intents}")
            L += [f"  - {e}" for e in r.examples.split(" | ") if e]
            L.append("")
    open(os.path.join(tdir, "case_topic_review.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"[s4t review] topics={len(rv)} linked={(rv['연결사건'] != '').sum()} -> {tdir}")


# ---------------------------------------------------------------- candidates

def load_cases(out_root):
    rows = []
    for name, d in category_dirs(out_root):
        p = os.path.join(d, "codebook.json")
        if os.path.exists(p):
            cb = json.load(open(p, encoding="utf-8"))
            ev = cb.get("사건_근거토픽", {})       # 4a단계에서 사건을 만들 때 근거로 삼은 카테고리 토픽 번호
            rows += [{"사건": c, "category": name, "근거": [str(t) for t in ev.get(c, [])]}
                     for c in cb.get("사건_목록", []) if c]
    return pd.DataFrame(rows)


def load_label_cases(out_root, tag):
    """골드 Claude 라벨 등 labels_<tag>.jsonl 의 사건 → {(category, dialog_id): 사건}"""
    out = {}
    for name, d in category_dirs(out_root):
        p = os.path.join(d, f"labels_{tag}.jsonl")
        if os.path.exists(p):
            for r in C.read_jsonl(p):
                out[(name, r["dialog_id"])] = r["label"].get("사건", "")
    return out


def cmd_candidates(a):
    tdir, tpath = tree_path(a.out_root)
    tree = json.load(open(tpath, encoding="utf-8"))
    info = pd.read_csv(os.path.join(tdir, "pooled_topic_info.csv")).fillna("")
    dlg = pd.read_csv(os.path.join(tdir, "pooled_dialogs.csv"), dtype=str).fillna("")
    cents = np.load(os.path.join(tdir, "pooled_centroids.npy"))
    cidx = pd.read_csv(os.path.join(tdir, "pooled_centroids_index.csv"))["ptopic"].tolist()
    cases = load_cases(a.out_root)
    if cases.empty:
        raise SystemExit("codebook.json 사건_목록이 비어 있습니다 (4a단계를 먼저 하세요).")

    # 연결 근거 ① 근거토픽: 통합 토픽의 대화가 원래 어느 (카테고리, 토픽)에서 왔고, 그 토픽을 근거로 삼은 사건이 무엇인가
    owner = {f"{c.category}:{t}": k for k, c in cases.iterrows() for t in c.근거}
    dlg["근거사건"] = (dlg["category"] + ":" + dlg["topic"]).map(owner)
    case_label = lambda k: f"{cases.loc[k, '사건']}[{cases.loc[k, 'category'][:2]}]"

    # 연결 근거 ② 라벨: 골드 Claude 라벨이 붙은 대화가 어느 통합 토픽에 있나
    lab = load_label_cases(a.out_root, a.label_tag)
    dlg["사건라벨"] = [lab.get((c, i), "") for c, i in zip(dlg["category"], dlg["dialog_id"])]
    case_key = {(r.category, r.사건): k for k, r in cases.iterrows()}

    # 연결 근거 ③ 이름 유사도: 사건명 임베딩 · 토픽 중심(대화 임베딩 평균). 가장 약한 근거라 기준을 높게 둔다
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(a.model)
    cemb = st.encode(cases["사건"].tolist(), normalize_embeddings=True, show_progress_bar=False)
    sims = cemb @ cents.T                                    # (사건 수, 토픽 수)
    col = {t: i for i, t in enumerate(cidx)}

    link_rows = []
    for _, r in info.iterrows():
        j = col[r.ptopic]
        order = np.argsort(-sims[:, j])[:3]
        top = [(int(k), float(sims[k, j])) for k in order]
        sub_all = dlg[dlg["ptopic"] == str(r.ptopic)]
        cov = sub_all["근거사건"].value_counts() / len(sub_all)
        how, k_link = "없음", None
        if len(cov) and cov.iloc[0] >= a.cover_min:
            how, k_link = "근거토픽", int(cov.index[0])
        sub = sub_all[sub_all["사건라벨"] != ""]
        lab_vc = (sub["category"] + "|" + sub["사건라벨"]).value_counts()
        lab_case, lab_n = "", 0
        if len(lab_vc):
            c_, s_ = lab_vc.index[0].split("|", 1)
            lab_case, lab_n = s_, int(lab_vc.iloc[0])
            if (k_link is None and s_ != "기타" and lab_n >= a.label_min and lab_n / len(sub) >= 0.5
                    and (c_, s_) in case_key):
                how, k_link = "라벨", case_key[(c_, s_)]
        if k_link is None and top[0][1] >= a.link_thr and top[0][1] - top[1][1] >= a.link_margin:
            how, k_link = "이름유사도", top[0][0]
        link_rows.append({
            "ptopic": r.ptopic, "연결방법": how, "연결사건": cases.loc[k_link, "사건"] if k_link is not None else "",
            "연결사건_카테고리": cases.loc[k_link, "category"] if k_link is not None else "",
            "근거토픽_구성": "; ".join(f"{case_label(int(k))} {v:.0%}" for k, v in cov.items() if v >= 0.1),
            "근거토픽_없는비율": round(1 - cov.sum(), 2),
            "라벨_최빈사건": f"{lab_case}({lab_n}/{len(sub)})" if len(sub) else "",
            "유사도_상위3": "; ".join(f"{case_label(k)} {s:.2f}" for k, s in top),
            "유사도_1위": round(top[0][1], 3),
        })
    links = info.merge(pd.DataFrame(link_rows), on="ptopic")
    links.to_csv(os.path.join(tdir, "topic_case_links.csv"), index=False, encoding="utf-8-sig")

    # 후보표: 기존 사건 1행씩 + 어느 사건에도 연결되지 않은 토픽 1행씩
    big = {b["name"]: re.compile(b["키워드"]) for b in tree["대주제"]}
    q_re, urgent_re = re.compile(tree.get("질문형_이름", "$^")), re.compile(tree.get("긴급_키워드", "$^"))
    total = len(dlg)
    cand = []
    for k, c in cases.iterrows():
        lt = links[(links["연결사건"] == c.사건) & (links["연결사건_카테고리"] == c.category)]
        n = int(lt["n_dialogs"].sum())
        sub = dlg[dlg["ptopic"].isin(lt["ptopic"].astype(str))]
        b, bp, _ = majority(sub["대주제"]) if n else ("", np.nan, 0)
        m, mp, _ = majority(sub.loc[sub["대주제"] == b, "중주제"]) if b else ("", np.nan, 0)
        if not b:                                         # 토픽 근거가 없으면 사건명 키워드로
            b = tag_one(c.사건, big)
        best = int(np.argmax(sims[k]))
        own = case_label(k)
        ev_n = int((dlg["근거사건"] == k).sum())          # 4a단계 근거 토픽에 속한 대화 수
        # 같은 통합 토픽에 함께 들어온 다른 사건 (근거토픽 기준 15% 이상) → 합칠 후보. 없으면 이름이 비슷한 사건
        shared = sorted({x.rsplit(" ", 1)[0] for s in lt["근거토픽_구성"] for x in s.split("; ")
                         if x and x.rsplit(" ", 1)[0] != own and int(x.rsplit(" ", 1)[1][:-1]) >= 15})
        near = shared or [case_label(x) for x in np.argsort(-(cemb @ cemb[k]))[1:4]
                          if float(cemb[x] @ cemb[k]) >= a.dup_case_thr]
        flags = []
        if n == 0:
            flags.append("토픽근거없음" + (f"(근거 대화 {ev_n}건이 다른 사건 토픽에 흡수)" if ev_n
                                          else f"(최고 유사 토픽 {cidx[best]}, {sims[k, best]:.2f})"))
        if n and sub["category"].value_counts(normalize=True).iloc[0] < 0.8:
            flags.append("여러파일")
        if n and bp == bp and bp < 0.7:
            flags.append("대주제애매")
        if q_re.search(c.사건):
            flags.append("질문형이름")
        if n / total >= a.wide_share:
            flags.append("너무넓음")
        if shared:
            flags.append("같은토픽사건")
        elif near:
            flags.append("비슷한사건")
        cand.append({"구분": "기존사건", "후보": c.사건, "출처_카테고리": c.category, "대화수": n, "근거대화수": ev_n,
                     "근거토픽": ", ".join(f"{t}({x})" for t, x in zip(lt["ptopic"], lt["n_dialogs"])),
                     "파일구성": mix(sub["category"]) if n else "", "대주제": b, "대주제순도": bp, "중주제": m, "중주제순도": mp,
                     "긴급": bool(urgent_re.search(c.사건)), "플래그": " ".join(flags), "비슷한사건": ", ".join(near),
                     "상위단어": "; ".join(", ".join(w.split(", ")[:4]) for w in lt["top_words"].head(3)),
                     "예시": " | ".join(" | ".join(e.split(" | ")[:2]) for e in lt["examples"].head(2))})
    for _, r in links[links["연결방법"] == "없음"].iterrows():
        flags = ["새후보"] + (["여러파일"] if r.파일순도 < 0.8 else []) + (["대주제애매"] if r.대주제순도 != "" and r.대주제순도 < 0.7 else [])
        cand.append({"구분": "새후보", "후보": f"(토픽 {r.ptopic}) " + ", ".join(r.top_words.split(", ")[:4]),
                     "출처_카테고리": r.주파일, "대화수": int(r.n_dialogs), "근거대화수": 0, "근거토픽": f"{r.ptopic}({r.n_dialogs})",
                     "파일구성": r.파일구성, "대주제": r.대주제, "대주제순도": r.대주제순도, "중주제": r.중주제, "중주제순도": r.중주제순도,
                     "긴급": bool(urgent_re.search(r.top_words + " " + r.examples)), "플래그": " ".join(flags),
                     "비슷한사건": r.근거토픽_구성 or r.유사도_상위3, "상위단어": r.top_words, "예시": r.examples})
    cand = pd.DataFrame(cand)
    order = {b["name"]: i for i, b in enumerate(tree["대주제"])}
    cand["_o"] = cand["대주제"].map(lambda x: order.get(x, 99))
    cand = cand.sort_values(["_o", "중주제", "대화수"], ascending=[True, True, False]).drop(columns="_o")
    cand.to_csv(os.path.join(tdir, "subtopic_candidates.csv"), index=False, encoding="utf-8-sig")
    write_candidates_md(tdir, cand, links, cases, a)
    print(f"[s4t candidates] cases={len(cases)} topics={len(links)} linked={int((links['연결방법'] != '없음').sum())} "
          f"new={int((cand['구분'] == '새후보').sum())} -> {tdir}")


def write_candidates_md(tdir, cand, links, cases, a):
    lk = links["연결방법"].value_counts()
    ex = cand[cand["구분"] == "기존사건"]
    L = ["# 4t-2 소주제 후보", "",
         "통합 토픽을 기존 사건 목록과 연결한 결과다. Claude가 이 표를 읽고 `subtopic_draft.md`(소주제 초안)를 쓴다. "
         "단계 설명과 검증 방법은 `README_단계설명.md`.", "",
         "## 검증 4. 토픽–사건 연결", "",
         f"- 기존 사건 {len(cases)}개 ({', '.join(f'{k} {v}' for k, v in cases['category'].value_counts().sort_index().items())})",
         f"- 근거 토픽이 기록된 사건 {(cases['근거'].str.len() > 0).sum()}개 (codebook.json `사건_근거토픽`)",
         f"- 통합 토픽 {len(links)}개 → 근거토픽으로 연결 {lk.get('근거토픽', 0)}, 라벨로 {lk.get('라벨', 0)}, "
         f"이름 유사도로 {lk.get('이름유사도', 0)}, 연결 안 됨 {lk.get('없음', 0)}",
         "- 연결 규칙 (위에서부터 먼저 맞는 것):",
         f"  1. **근거토픽:** 통합 토픽 대화의 {a.cover_min:.0%} 이상이 한 사건의 근거 토픽(카테고리별 3단계 토픽)에서 왔으면 그 사건",
         f"  2. **라벨:** 골드 Claude 라벨(`labels_{a.label_tag}.jsonl`)이 토픽 안에 {a.label_min}건 이상이고 과반이 한 사건이면 그 사건",
         f"  3. **이름유사도:** 사건명–토픽 중심 코사인 1위가 {a.link_thr} 이상이고 2위보다 {a.link_margin} 이상 높으면 그 사건 (가장 약한 근거)",
         "  4. 셋 다 아니면 새 후보",
         f"- 통합 토픽에 연결되지 않은 기존 사건: {(ex['대화수'] == 0).sum()}개 "
         f"(그중 근거 토픽 대화가 다른 사건 토픽에 흡수된 것 {((ex['대화수'] == 0) & (ex['근거대화수'] > 0)).sum()}개)", "",
         "### 무작위 연결 12건 (방법별 4건, 사람이 맞는지 확인)", "",
         "| 토픽 | 방법 | 연결 사건 | 근거토픽 구성 | 라벨 최빈 | 상위 단어 | 예시 |", "|---|---|---|---|---|---|---|"]
    for how in ["근거토픽", "라벨", "이름유사도"]:
        g = links[links["연결방법"] == how]
        for _, r in g.sample(min(4, len(g)), random_state=0).iterrows():
            L.append(f"| {r.ptopic} | {r.연결방법} | {r.연결사건} | {r.근거토픽_구성} | {r.라벨_최빈사건} | "
                     f"{', '.join(r.top_words.split(', ')[:4])} | {' / '.join(r.examples.split(' | ')[:2])} |")
    L += ["", "## 플래그 뜻", "",
          "| 플래그 | 뜻 | 할 일 |", "|---|---|---|",
          "| 여러파일 | 근거 토픽의 대화가 한 파일에서 80% 미만 | 다른 카테고리의 비슷한 사건과 합칠지 본다 |",
          "| 대주제애매 | 상품군 순도 0.7 미만 | 부모 대주제를 사람이 정한다 (고객이 가진 상품 기준) |",
          "| 질문형이름 | 이름이 '문의·방법·금액·안내'로 끝남 | 상황 이름으로 바꾸거나 다른 소주제의 FAQ로 보낸다 |",
          f"| 너무넓음 | 전체 대화의 {a.wide_share:.0%} 이상 | 나눌지 본다 |",
          "| 같은토픽사건 | 같은 통합 토픽에 다른 사건(다른 카테고리 포함)의 근거 대화가 15% 이상 함께 있음 | 하나로 합칠 후보 (강한 근거) |",
          f"| 비슷한사건 | 같은토픽사건은 없지만 사건명 유사도 {a.dup_case_thr} 이상인 사건이 있음 | 합칠 후보 (약한 근거) |",
          "| 토픽근거없음 | 연결된 통합 토픽이 없음 | 드물지만 필요한 사건인지(예: 상속) 확인. 커버리지 점검 대상 |",
          "| 새후보 | 어느 사건에도 연결되지 않은 통합 토픽 | 새 소주제로 만들지, 기존 소주제에 넣을지, 버릴지 |", "",
          "## 후보표 (대주제 → 중주제 → 대화 수 순)", ""]
    for b, g in cand.groupby("대주제", sort=False):
        L += [f"### {b or '(대주제 없음)'}", "", "| 구분 | 후보 | 출처 | 대화 | 중주제(순도) | 통합 토픽 | 파일 구성 | 긴급 | 플래그 | 합칠 후보 | 상위 단어 | 예시 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            L.append(f"| {r.구분} | {r.후보} | {r.출처_카테고리[:2]} | {r.대화수} | {r.중주제}({r.중주제순도}) | {r.근거토픽} | {r.파일구성} | "
                     f"{'●' if r.긴급 else ''} | {r.플래그} | {r.비슷한사건} | {', '.join(str(r.상위단어).split(', ')[:5])} | "
                     f"{' / '.join(str(r.예시).split(' | ')[:2])} |")
        L.append("")
    open(os.path.join(tdir, "subtopic_candidates.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "review", "candidates"])
    ap.add_argument("--n-examples", type=int, default=6, help="review: 토픽마다 보여 줄 원문 예시 수")
    ap.add_argument("--turns", type=int, default=4, help="review: 예시마다 보여 줄 고객 발화 수 (앞에서부터)")
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="3단계와 같은 임베딩 모델")
    ap.add_argument("--params", default=None, help="매개변수 파일 (기본: 02.분석/_params/topic_params.json)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refit-umap", action="store_true", help="저장된 UMAP 결과(pooled_umap5.npy)를 쓰지 않고 새로 계산")
    ap.add_argument("--label-tag", default="gold-claude", help="연결에 쓸 labels_<tag>.jsonl")
    ap.add_argument("--label-min", type=int, default=2, help="라벨로 연결할 최소 라벨 대화 수")
    ap.add_argument("--cover-min", type=float, default=0.3, help="근거토픽 연결 기준 (통합 토픽 대화 중 한 사건 근거 토픽에서 온 비율)")
    ap.add_argument("--link-thr", type=float, default=0.6, help="사건명–토픽 중심 유사도 연결 기준")
    ap.add_argument("--link-margin", type=float, default=0.05, help="유사도 1위와 2위 차이 최소값")
    ap.add_argument("--dup-case-thr", type=float, default=0.8, help="'비슷한 사건' 표시 기준 (사건명끼리 유사도)")
    ap.add_argument("--wide-share", type=float, default=0.03, help="'너무넓음' 기준 (전체 대화 중 비율)")
    a = ap.parse_args()
    C.setup_stdout()
    {"pool": cmd_pool, "review": cmd_review, "candidates": cmd_candidates}[a.cmd](a)


if __name__ == "__main__":
    main()
