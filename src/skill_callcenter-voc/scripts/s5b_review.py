"""5b단계: 골드표본 검토 화면 (gold_review.html).

사람 라벨러가 원문을 읽고 블라인드 라벨을 먼저 저장하면, 그 뒤에 Claude 1차 라벨·판단 이유가 열린다.
- 블라인드 라벨 → gold_A.csv / gold_B.csv 의 사건·해결경로·UI문제유형·서류 칸 (s6 카파 계산용)
- 대조 후 고친 값 → 최종_* 칸 (카파에는 쓰지 않는다)
원문 강조(서류명·채널·상품/특약)는 사전·키워드 기반이라 Claude 판단이 섞이지 않는다.

입력: gold_ids.txt, utterances.csv, codebook.json, labels_<tag>.jsonl, label_queue/<tag>/chunk_*.out.jsonl (reason)
산출물: gold_review.html
"""
import argparse
import glob
import json
import os

import pandas as pd

import common as C
import schema as S


def load_reasons(out, tag):
    reasons = {}
    for p in sorted(glob.glob(os.path.join(out, "label_queue", tag, "chunk_*.out.jsonl"))):
        for line in open(p, encoding="utf-8"):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(o.get("reason"), dict):
                reasons[o["dialog_id"]] = o["reason"]
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--tag", default="gold-claude", help="Claude 1차 라벨 labels_<tag>.jsonl")
    a = ap.parse_args()
    C.setup_stdout()

    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    cb = C.load_codebook(out)
    ids = open(os.path.join(out, "gold_ids.txt"), encoding="utf-8").read().split()
    u = pd.read_csv(os.path.join(out, "utterances.csv"), dtype=str).fillna("")
    u = u[u["dialog_id"].isin(ids)]
    u["문장번호"] = u["문장번호"].astype(int)
    dt = C.load_dialogs(out).set_index("dialog_id")
    ti = pd.read_csv(os.path.join(out, "topic_info.csv"), dtype=str).fillna("").set_index("topic")
    labels_p = os.path.join(out, f"labels_{a.tag}.jsonl")
    labels = S.read_labels(labels_p) if os.path.exists(labels_p) else {}
    reasons = load_reasons(out, a.tag)

    dialogs = []
    for did in ids:
        sub = u[u["dialog_id"] == did].sort_values("문장번호")
        topic = dt.at[did, "topic"] if "topic" in dt else ""
        dialogs.append({
            "id": did,
            "topic": topic,
            "top_words": ", ".join(ti.at[topic, "top_words"].split(", ")[:4]) if topic in ti.index else "",
            "utts": [{"n": int(r["문장번호"]), "spk": r["화자"], "text": r["발화"]} for _, r in sub.iterrows()],
            "claude": ({"label": labels[did], "reason": reasons.get(did)} if did in labels else None),
        })

    with open(os.path.join(C.SKILL_DIR, "references", "doc_synonyms.json"), encoding="utf-8") as f:
        syn = json.load(f)
    doc_terms = sorted({t for k, vs in syn.items() for t in [k, *vs] if len(t) >= 2}, key=len, reverse=True)
    chan_terms = sorted({t for k in ("sig_digital", "sig_offline") for t in C.SIGNALS[k].split("|")}, key=len, reverse=True)

    data = {
        "category": os.path.basename(out),
        "codebook": {"사건": S.case_values(cb), "사건_규칙": cb.get("사건_규칙", []),
                     "해결경로": cb["해결경로"], "UI문제유형": cb["UI문제유형"], "version": cb.get("version", "")},
        "highlight": {"doc": doc_terms, "channel": chan_terms},
        "dialogs": dialogs,
    }
    tpl = open(os.path.join(C.SKILL_DIR, "references", "gold_review_template.html"), encoding="utf-8").read()
    html = (tpl.replace("__TITLE__", os.path.basename(out).replace("_", " "))
               .replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    path = os.path.join(out, "gold_review.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    n_claude = sum(d["claude"] is not None for d in dialogs)
    print(f"[s5b] 골드 {len(dialogs)}건 (Claude 1차 라벨 {n_claude}건, 이유 {len(reasons)}건) -> {path}")


if __name__ == "__main__":
    main()
