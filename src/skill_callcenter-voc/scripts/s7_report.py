"""7단계: 결과 도출.

방안 A  planA_report.md, planA_case_route.csv, planA_topic_route.csv
        사건(·토픽) × 해결경로 교차표와 UI 개선 후보 순위, 근거 발화.
방안 B  planB_cases.json, onestop.html
        사건별 긴급조치·조건별 서류·처리 방법·FAQ 집계와 원스톱 페이지 프로토타입.
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

import pandas as pd

import common as C
import schema as S

FIND = ["앱_셀프해결", "앱_기능있으나못찾음"]      # 앱에 있는데 전화함 → 탐색·안내 개선
OFFLINE = ["앱_미지원_오프라인"]                   # 오프라인 절차 → 디지털 전환·원스톱 후보


def norm_key(s):
    return re.sub(r"[\s.,?!~·]+", "", s)


def top_counts(items, k):
    """표기만 다른 문자열을 묶어 세고, 가장 흔한 표기를 대표로 쓴다."""
    groups = defaultdict(Counter)
    for s in items:
        groups[norm_key(s)][s.strip()] += 1
    ranked = sorted(groups.values(), key=lambda c: -sum(c.values()))
    return [(c.most_common(1)[0][0], sum(c.values())) for c in ranked[:k]]


def evidence(transcript, nums, k=2):
    lines = {int(m.group(1)): m.group(2) for m in re.finditer(r"^\[(\d+)\] (.+)$", transcript, re.M)}
    return [lines[n] for n in nums[:k] if n in lines]


def faq_embed(questions, model_name, thr):
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import AgglomerativeClustering
    uniq = list(dict.fromkeys(questions))
    if len(uniq) < 2:
        return top_counts(questions, 8)
    emb = SentenceTransformer(model_name).encode(uniq, normalize_embeddings=True)
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average").fit(emb)
    cnt = Counter(questions)
    groups = defaultdict(list)
    for q, c in zip(uniq, cl.labels_):
        groups[c].append(q)
    ranked = sorted(groups.values(), key=lambda qs: -sum(cnt[q] for q in qs))
    return [(max(qs, key=lambda q: cnt[q]), sum(cnt[q] for q in qs)) for qs in ranked[:8]]


def plan_a(df, out, min_n):
    routes = list(df["해결경로"].cat.categories)
    ct = pd.crosstab(df["사건"], df["해결경로"]).reindex(columns=routes, fill_value=0)
    ct["대화수"] = ct.sum(axis=1)
    ct["탐색개선_비중"] = (ct[FIND].sum(axis=1) / ct["대화수"]).round(2)
    ct["오프라인_비중"] = (ct[OFFLINE].sum(axis=1) / ct["대화수"]).round(2)
    ct["앱개선_후보건수"] = ct[FIND + OFFLINE].sum(axis=1)
    ct = ct.sort_values(["앱개선_후보건수", "대화수"], ascending=False)
    ct.to_csv(os.path.join(out, "planA_case_route.csv"), encoding="utf-8-sig")

    if "topic" in df and df["topic"].ne("").any():
        ti = os.path.join(out, "topic_info.csv")
        names = {}
        if os.path.exists(ti):
            t = pd.read_csv(ti, dtype=str).fillna("")
            names = {r["topic"]: f"{r['topic']}: " + ", ".join(r["top_words"].split(", ")[:3]) for _, r in t.iterrows()}
        tt = pd.crosstab(df["topic"].map(lambda x: names.get(x, x)), df["해결경로"]).reindex(columns=routes, fill_value=0)
        tt.to_csv(os.path.join(out, "planA_topic_route.csv"), encoding="utf-8-sig")

    lines = [f"# 방안 A — 금융앱 UI 개선 후보 ({os.path.basename(out)})\n",
             f"- 라벨된 대화 {len(df)}건. 시나리오 기반 구축 데이터라 **건수는 실제 콜 비율이 아닙니다.** "
             "우선순위는 앱 리뷰 분석 결과와 교차 확인하세요.",
             "- 탐색개선 = 앱_셀프해결 + 앱_기능있으나못찾음 (앱에 있는데 전화함), 오프라인 = 앱_미지원_오프라인 (디지털 전환·원스톱 후보)\n",
             "## 해결경로 전체 분포\n", "| 해결경로 | 대화 | 비율 |", "|---|---|---|"]
    for r, n in df["해결경로"].value_counts().items():
        lines.append(f"| {r} | {n} | {n / len(df):.0%} |")
    lines += ["\n## UI문제유형 전체 분포\n", "| 유형 | 대화 | 비율 |", "|---|---|---|"]
    for r, n in df["UI문제유형"].value_counts().items():
        lines.append(f"| {r} | {n} | {n / len(df):.0%} |")
    lines += [f"\n## 사건별 UI 개선 후보 (대화 {min_n}건 이상)\n",
              "| 사건 | 대화 | 탐색개선 | 오프라인 | 주된 UI문제 | 근거 발화 |", "|---|---|---|---|---|---|"]
    for case, r in ct[ct["대화수"] >= min_n].iterrows():
        sub = df[df["사건"] == case]
        ui = ", ".join(f"{k}({v})" for k, v in sub["UI문제유형"].value_counts().head(2).items())
        cand = sub[sub["해결경로"].isin(FIND + OFFLINE)]
        ev = []
        for _, x in cand.head(2).iterrows():
            ev += [f"{x['dialog_id']} {e}" for e in evidence(x["transcript"], x["근거_문장"], 1)]
        lines.append(f"| {case} | {int(r['대화수'])} | {r['탐색개선_비중']:.0%} | {r['오프라인_비중']:.0%} | {ui} | "
                     f"{' / '.join(ev).replace('|', '¦')} |")
    with open(os.path.join(out, "planA_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return ct


def plan_b(df, out, ct, a):
    lookup = C.load_doc_synonyms()
    cases = []
    for case, sub in df.groupby("사건"):
        if len(sub) < a.min_n or case == "기타":
            continue
        cond_n, cond_docs, unknown = Counter(), defaultdict(Counter), Counter()
        for lst in sub["조건별_서류"]:
            seen = set()
            for c in lst:
                seen.add(c["조건"])
                for d in set(c["서류"]):
                    name, known = C.normalize_doc(d, lookup)
                    cond_docs[c["조건"]][name] += 1
                    if not known:
                        unknown[name] += 1
            for c in seen:
                cond_n[c] += 1
        conditions = []
        for cond in sorted(cond_docs, key=lambda c: (c != "공통", -cond_n[c])):
            docs = [{"서류": d, "대화수": n, "사전등록": d not in unknown,
                     "검증필요": n < 2 or n / cond_n[cond] < a.min_share}
                    for d, n in cond_docs[cond].most_common()]
            conditions.append({"조건": cond, "대화수": cond_n[cond], "서류": docs})
        qs = [q for lst in sub["고객_후속질문"] for q in lst]
        faq = faq_embed(qs, a.faq_model, a.faq_thr) if a.faq_embed and qs else top_counts(qs, 8)
        row = ct.loc[case] if case in ct.index else None
        cases.append({
            "사건": case, "대화수": len(sub),
            "오프라인_비중": float(row["오프라인_비중"]) if row is not None else 0.0,
            "탐색개선_비중": float(row["탐색개선_비중"]) if row is not None else 0.0,
            "긴급조치": top_counts([x for l in sub["긴급조치"] for x in l], 5),
            "채널": Counter(x for l in sub["채널"] for x in l).most_common(),
            "처리_절차": top_counts([x for l in sub["처리_절차"] for x in l], 6),
            "조건": conditions,
            "FAQ": faq,
            "출처_대화": sub["dialog_id"].head(10).tolist(),
        })
    cases.sort(key=lambda c: (-c["오프라인_비중"] * c["대화수"], -c["대화수"]))
    with open(os.path.join(out, "planB_cases.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    tpl = open(os.path.join(C.SKILL_DIR, "references", "onestop_template.html"), encoding="utf-8").read()
    data = json.dumps(cases, ensure_ascii=False).replace("</", "<\\/")
    html = tpl.replace("__TITLE__", os.path.basename(out).replace("_", " ")).replace("__DATA__", data)
    with open(os.path.join(out, "onestop.html"), "w", encoding="utf-8") as f:
        f.write(html)
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--labels", default="", help="labels_*.jsonl (기본: 가장 최근 것)")
    ap.add_argument("--min-n", type=int, default=3, help="사건으로 보고·페이지화할 최소 대화 수")
    ap.add_argument("--min-share", type=float, default=0.2, help="조건 내 언급 비율이 이보다 낮으면 '검증 필요'")
    ap.add_argument("--faq-embed", action="store_true", help="후속질문을 임베딩으로 군집화 (기본: 표기 정규화만)")
    ap.add_argument("--faq-model", default="jhgan/ko-sroberta-multitask")
    ap.add_argument("--faq-thr", type=float, default=0.25, help="코사인 거리 임계값")
    a = ap.parse_args()
    C.setup_stdout()

    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    cb = C.load_codebook(out)
    path = a.labels or C.latest_labels(out)
    labels = S.read_labels(path)
    df = C.load_dialogs(out)
    df = df[df["dialog_id"].isin(labels)].copy()
    for k in ("사건", "해결경로", "UI문제유형", "근거_문장", "긴급조치", "채널", "처리_절차", "조건별_서류", "고객_후속질문"):
        df[k] = df["dialog_id"].map(lambda d: labels[d][k])
    df["해결경로"] = pd.Categorical(df["해결경로"], categories=S.codes(cb, "해결경로"))
    ct = plan_a(df, out, a.min_n)
    cases = plan_b(df, out, ct, a)
    print(f"[s7] labels={os.path.basename(path)} n={len(df)} 사건페이지={len(cases)} -> {out}")


if __name__ == "__main__":
    main()
