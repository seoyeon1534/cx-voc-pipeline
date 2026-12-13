"""3단계: 문장 임베딩 + 거의 중복 표시 + BERTopic (고객 첫 2개 실질 발화 기준).

GPU가 있으면 자동으로 사용한다 (코랩 T4에서도 같은 스크립트가 그대로 돈다).
산출물: embeddings.npy, dialog_topics.csv, topic_info.csv, s3_summary.md
"""
import argparse
import os

import numpy as np
import pandas as pd

import common as C
import topic_params as TP

DEFAULT_MODEL = "jhgan/ko-sroberta-multitask"


def near_dup_groups(emb, thr):
    """코사인 유사도 >= thr 인 대화들을 union-find로 묶는다. emb는 L2 정규화 상태."""
    n = len(emb)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    step = 1024
    for s in range(0, n, step):
        sims = emb[s:s + step] @ emb.T
        for i, j in zip(*np.where(sims >= thr)):
            a, b = find(s + i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--params", default=None, help="매개변수 파일 (기본: 02.분석/_params/topic_params.json)")
    # 아래 옵션은 매개변수 파일 값을 이번 실행에서만 덮어쓴다 (실행 기록 s3_manifest.json 에 최종값이 남는다)
    ap.add_argument("--model", default=None)
    ap.add_argument("--text", default=None, choices=["first_customer", "first2_customer", "customer_text"])
    ap.add_argument("--dup-thr", type=float, default=None)
    ap.add_argument("--min-topic-size", type=int, default=None, help="HDBSCAN min_cluster_size (기본: 대화 수/150, 최소 15)")
    ap.add_argument("--nr-topics", default=None, help="'auto', 'none', 또는 정수")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--refit-umap", action="store_true", help="저장된 UMAP 결과를 쓰지 않고 새로 계산")
    a = ap.parse_args()
    C.setup_stdout()

    p = TP.load(a.out_root, a.params)
    for key, v in [("임베딩.model", a.model), ("임베딩.text", a.text), ("중복.dup_thr", a.dup_thr),
                   ("HDBSCAN.min_cluster_size", a.min_topic_size), ("UMAP.seed", a.seed),
                   ("토픽수.nr_topics", None if a.nr_topics in (None, "none") else
                    ("auto" if a.nr_topics == "auto" else int(a.nr_topics)))]:
        if v is not None:
            p = TP.with_value(p, key, v)

    import torch
    from sentence_transformers import SentenceTransformer

    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    df = pd.read_csv(os.path.join(out, "dialogs.csv"), dtype=str).fillna("")
    docs = TP.docs_from(df, p)

    # ①② 문서 텍스트 → 문장 임베딩
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[s3] device={device} model={p['임베딩']['model']} n={len(docs)}")
    st = SentenceTransformer(p["임베딩"]["model"], device=device)
    emb_path = os.path.join(out, "embeddings.npy")
    emb = st.encode(docs, batch_size=64, show_progress_bar=False, normalize_embeddings=p["임베딩"]["normalize"])
    np.save(emb_path, emb)

    grp = near_dup_groups(emb, p["중복"]["dup_thr"])
    df["dup_group"] = grp
    df["dup_size"] = df.groupby("dup_group")["dialog_id"].transform("count")
    df["dup_rep"] = (~df.duplicated("dup_group")).astype(int)  # 그룹 대표 1건만 1

    # ③ UMAP (설정 해시별 캐시) → ④~⑦ HDBSCAN·kiwi·CountVectorizer·c-TF-IDF
    reduced, umap_file, reused = TP.reduce_cached(emb, p, out, "s3", df["dialog_id"].tolist(), refit=a.refit_umap)
    n = len(docs)
    mts = TP.min_cluster_size(p, n)
    tok = TP.tokenizer(p, os.path.join(out, "utterances.csv"))
    topics, topic_model = TP.fit_bertopic(docs, reduced, p, mts, tok)
    df["topic"] = topics
    TP.write_manifest(os.path.join(out, "s3_manifest.json"), "s3 topics", p, category=a.category, n_dialogs=n,
                      device=device, min_cluster_size=mts, umap_cache=os.path.basename(umap_file), umap_reused=reused,
                      n_topics=int(len(set(topics)) - (-1 in topics)),
                      outlier_rate=round(float(np.mean(np.array(topics) == -1)), 4))

    info = topic_model.get_topic_info()
    rep_rows = []
    for _, r in info.iterrows():
        t = r["Topic"]
        sub = df[df["topic"] == t]
        words = [w for w, _ in (topic_model.get_topic(t) or [])][:10]
        examples = sub.drop_duplicates("dup_group")["first_customer"].head(6).tolist()
        rep_rows.append({
            "topic": t, "n_dialogs": len(sub), "n_unique": int(sub["dup_rep"].astype(int).sum()),
            "top_words": ", ".join(words),
            "top_intents": ", ".join(f"{k}({v})" for k, v in sub["intent_norm"].value_counts().head(3).items()),
            "sig_offline_rate": round(sub["sig_offline"].astype(int).mean(), 2),
            "sig_digital_rate": round(sub["sig_digital"].astype(int).mean(), 2),
            "sig_document_rate": round(sub["sig_document"].astype(int).mean(), 2),
            "examples": " | ".join(examples),
        })
    tinfo = pd.DataFrame(rep_rows)
    tinfo.to_csv(os.path.join(out, "topic_info.csv"), index=False, encoding="utf-8-sig")
    df[["dialog_id", "topic", "dup_group", "dup_size", "dup_rep"]].to_csv(
        os.path.join(out, "dialog_topics.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(out, "s3_summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# 3단계 요약 — 임베딩·중복·BERTopic\n\n- 입력 텍스트: `{p['임베딩']['text']}`, "
                f"모델 `{p['임베딩']['model']}` ({device})\n- 매개변수: `_params/topic_params.json`, 실행 기록 `s3_manifest.json`\n")
        f.write(f"- 거의 중복(코사인 ≥ {p['중복']['dup_thr']}) 제거 후 고유 대화 {int(df['dup_rep'].sum())} / {n}건\n")
        f.write(f"- min_topic_size={mts}, 토픽 {len(tinfo) - (tinfo['topic'] == -1).sum()}개, "
                f"이상치(-1) {int((df['topic'] == -1).sum())}건\n\n")
        f.write("| 토픽 | 대화 | 고유 | 상위 단어 | 상위 의도 | 방문·서류 | 디지털 | 예시 |\n|---|---|---|---|---|---|---|---|\n")
        for _, r in tinfo.iterrows():
            ex = r["examples"].split(" | ")[:2]
            f.write(f"| {r['topic']} | {r['n_dialogs']} | {r['n_unique']} | {r['top_words']} | {r['top_intents']} | "
                    f"{r['sig_offline_rate']:.0%} | {r['sig_digital_rate']:.0%} | {' / '.join(ex)} |\n")
    print(f"[s3] topics={len(tinfo)} unique={int(df['dup_rep'].sum())} -> {out}")


if __name__ == "__main__":
    main()
