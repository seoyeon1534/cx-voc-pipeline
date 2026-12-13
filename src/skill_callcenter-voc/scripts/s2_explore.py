"""2단계: kiwipiepy 토큰화 + TF-IDF 특징어 (고객 텍스트만).

- 데이터의 `용어사전`·`개체명` 필드에서 금융 용어를 뽑아 kiwi 사용자 사전에 등록한다.
- 산출물: tokens.csv (dialog_id, tokens), tfidf_overall.csv, tfidf_by_intent.csv, s2_summary.md
"""
import argparse
import csv
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import TfidfVectorizer

import common as C

KEEP_TAGS = {"NNG", "NNP", "SL", "XR"}
VERB_TAGS = {"VV", "VA"}
STOP = {"것", "수", "거", "때", "점", "말씀", "부분", "정도", "혹시", "문의", "확인", "고객", "상담", "안녕", "감사", "번호",
        "그럼", "제가", "저희", "아니요", "수고", "드리다", "알리다", "되다", "하다", "있다", "없다", "그렇다", "이렇다", "어떻다",
        "궁금", "궁금하다", "관련", "내용", "가능", "경우", "다시", "지금", "오늘", "어제", "성함", "이름", "생년월일", "자리"}
# 익명화 토큰(OOO, OO아파트, OOO호 ...)과 숫자 토큰 제거
MASK_RE = re.compile(r"(OO|ㅇㅇ|00|XX|\*\*)|^\d+$")


def build_kiwi(utt_csv):
    """utt_csv: utterances.csv 경로 하나 또는 여러 개(list). 용어사전·개체명을 사용자 사전에 넣는다."""
    kiwi = Kiwi()
    paths = [utt_csv] if isinstance(utt_csv, str) else list(utt_csv)
    u = pd.concat([pd.read_csv(p, dtype=str, usecols=["용어사전", "개체명"]) for p in paths]).fillna("")
    terms = Counter()
    for field in ("용어사전", "개체명"):
        for s in u[field]:
            for t in re.split(r"[,/]", s):
                t = t.strip()
                if 2 <= len(t) <= 12 and re.fullmatch(r"[가-힣A-Za-z0-9]+", t):
                    terms[t] += 1
    added = 0
    for t, n in terms.items():
        if n >= 3 and re.search(r"[가-힣]", t):
            try:
                kiwi.add_user_word(t, "NNP", 0)
                added += 1
            except Exception:
                pass
    return kiwi, added


def tokenize(kiwi, texts, with_verbs=True):
    out = []
    for res in kiwi.tokenize(texts):
        toks = []
        for t in res:
            if MASK_RE.search(t.form):
                continue
            if t.tag in KEEP_TAGS and len(t.form) >= 2 and t.form not in STOP:
                toks.append(t.form)
            elif with_verbs and t.tag in VERB_TAGS and len(t.form) >= 2 and t.form + "다" not in STOP:
                toks.append(t.form + "다")
        out.append(toks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--top-intents", type=int, default=20)
    a = ap.parse_args()
    C.setup_stdout()

    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    df = pd.read_csv(os.path.join(out, "dialogs.csv"), dtype=str).fillna("")
    kiwi, added = build_kiwi(os.path.join(out, "utterances.csv"))
    toks = tokenize(kiwi, df["customer_text"].tolist())
    df["tokens"] = [" ".join(t) for t in toks]
    df[["dialog_id", "tokens"]].to_csv(os.path.join(out, "tokens.csv"), index=False, encoding="utf-8-sig")

    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=3, max_df=0.5)
    X = vec.fit_transform(df["tokens"])
    vocab = np.array(vec.get_feature_names_out())
    mean = np.asarray(X.mean(axis=0)).ravel()
    dfreq = np.asarray((X > 0).sum(axis=0)).ravel()
    order = mean.argsort()[::-1][:100]
    pd.DataFrame({"term": vocab[order], "mean_tfidf": mean[order].round(4), "doc_freq": dfreq[order]}) \
        .to_csv(os.path.join(out, "tfidf_overall.csv"), index=False, encoding="utf-8-sig")

    # 의도 그룹별 특징어: 그룹 평균 TF-IDF - 전체 평균 (상대적으로 두드러지는 단어)
    rows = []
    for intent, n in df["intent_norm"].value_counts().head(a.top_intents).items():
        if not intent:
            continue
        mask = (df["intent_norm"] == intent).values
        g = np.asarray(X[mask].mean(axis=0)).ravel() - mean
        for rank, i in enumerate(g.argsort()[::-1][:15], 1):
            rows.append({"intent_norm": intent, "n_dialogs": n, "rank": rank, "term": vocab[i], "lift": round(g[i], 4)})
    pd.DataFrame(rows).to_csv(os.path.join(out, "tfidf_by_intent.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(out, "s2_summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# 2단계 요약 — TF-IDF (고객 텍스트)\n\n- kiwi 사용자 사전 등록 {added}개 (용어사전·개체명에서 3회 이상)\n")
        f.write(f"- 어휘 {len(vocab)}개 (min_df=3, max_df=0.5)\n\n## 전체 상위 40\n\n")
        f.write(", ".join(f"{vocab[i]}({dfreq[i]})" for i in order[:40]) + "\n\n## 의도별 특징어 상위 8\n\n")
        for intent, g in pd.DataFrame(rows).groupby("intent_norm", sort=False):
            f.write(f"- **{intent}** ({g['n_dialogs'].iloc[0]}건): {', '.join(g['term'].head(8))}\n")
    print(f"[s2] vocab={len(vocab)} userwords={added} -> {out}")


if __name__ == "__main__":
    main()
