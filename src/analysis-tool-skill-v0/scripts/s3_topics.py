"""3단계: 문장 임베딩 + 거의 중복 표시 + BERTopic (고객 첫 2개 실질 발화 기준).

GPU가 있으면 자동으로 사용한다 (코랩 T4에서도 같은 스크립트가 그대로 돈다).
산출물: embeddings.npy, dialog_topics.csv, topic_info.csv, s3_summary.md
"""
import argparse
import os

import numpy as np
import pandas as pd

import common as C
from s2_explore import MASK_RE, STOP, build_kiwi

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
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--text", default="first2_customer", choices=["first_customer", "first2_customer", "customer_text"])
    ap.add_argument("--dup-thr", type=float, default=0.95)
    ap.add_argument("--min-topic-size", type=int, default=0, help="0이면 대화 수/150 (최소 15)")
    ap.add_argument("--nr-topics", default="none", help="'auto', 'none', 또는 정수")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    C.setup_stdout()

    import torch
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    df = pd.read_csv(os.path.join(out, "dialogs.csv"), dtype=str).fillna("")
    docs = df[a.text].where(df[a.text] != "", df["customer_text"]).tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[s3] device={device} model={a.model} n={len(docs)}")
    st = SentenceTransformer(a.model, device=device)
    emb_path = os.path.join(out, "embeddings.npy")
    emb = st.encode(docs, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    np.save(emb_path, emb)

    grp = near_dup_groups(emb, a.dup_thr)
    df["dup_group"] = grp
    df["dup_size"] = df.groupby("dup_group")["dialog_id"].transform("count")
    df["dup_rep"] = (~df.duplicated("dup_group")).astype(int)  # 그룹 대표 1건만 1

    kiwi, _ = build_kiwi(os.path.join(out, "utterances.csv"))

    def kiwi_nouns(text):
        return [t.form for t in kiwi.tokenize(text)
                if t.tag in ("NNG", "NNP", "XR", "SL") and len(t.form) >= 2
                and t.form not in STOP and not MASK_RE.search(t.form)]

    n = len(docs)
    mts = a.min_topic_size or max(15, n // 150)
    nr = None if a.nr_topics == "none" else ("auto" if a.nr_topics == "auto" else int(a.nr_topics))
    topic_model = BERTopic(
        embedding_model=st,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=a.seed),
        hdbscan_model=HDBSCAN(min_cluster_size=mts, metric="euclidean", cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(tokenizer=kiwi_nouns, token_pattern=None, lowercase=False, min_df=2),
        nr_topics=nr,
        calculate_probabilities=False,
    )
    topics, _ = topic_model.fit_transform(docs, emb)
    df["topic"] = topics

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
        f.write(f"# 3단계 요약 — 임베딩·중복·BERTopic\n\n- 입력 텍스트: `{a.text}`, 모델 `{a.model}` ({device})\n")
        f.write(f"- 거의 중복(코사인 ≥ {a.dup_thr}) 제거 후 고유 대화 {int(df['dup_rep'].sum())} / {n}건\n")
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
