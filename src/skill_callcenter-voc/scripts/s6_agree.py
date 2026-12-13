"""6단계: 품질 검증. 골드표본(사람 A, B)과 LLM 라벨을 비교한다.

- 분류 (해결경로, UI문제유형, 사건): 코헨 카파 + 단순 일치율
- 서류 추출: 정밀도·재현율·F1 (서류명은 references/doc_synonyms.json 으로 정규화)
- gold_example_ids.txt 에 있는 대화(라벨링 예제로 답을 공개한 것)는 계산에서 뺀다.
- --pool: 여러 카테고리의 골드표본을 합쳐 해결경로·UI문제유형·서류를 본다 (카테고리당 50건 × 4 = 200건).
  사건은 카테고리마다 목록이 달라 합치지 않는다.
산출물: agree_report.md, agree_disagreements.csv (--pool 이면 out_root 에 agree_report_pooled.md, agree_disagreements_pooled.csv)
"""
import argparse
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import common as C
import schema as S


def read_gold(path):
    if not os.path.exists(path):
        return None
    g = pd.read_csv(path, dtype=str).fillna("")
    g = g[g["해결경로"].str.strip() != ""]
    return g.set_index("dialog_id") if len(g) else None


def doc_set(names, lookup):
    return {C.normalize_doc(n, lookup)[0] for n in names if n.strip()}


def prf(gold_sets, pred_sets):
    tp = sum(len(g & p) for g, p in zip(gold_sets, pred_sets))
    ng = sum(len(g) for g in gold_sets)
    npred = sum(len(p) for p in pred_sets)
    prec = tp / npred if npred else float("nan")
    rec = tp / ng if ng else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return prec, rec, f1


def kappa_line(name, axis, x, y):
    agree = sum(a == b for a, b in zip(x, y)) / len(x)
    k = cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else float("nan")
    verdict = "충분" if k >= 0.7 else ("보통" if k >= 0.4 else "낮음")
    return f"| {name} | {axis} | {len(x)} | {agree:.0%} | {k:.2f} | {verdict} |"


FITS = ["딱 맞음", "억지로 넣음", "맞는 사건 없음"]


def norm_fit(case, fit):
    """사건 적합도 정리. 기타 ⇔ '맞는 사건 없음' (코드북 v3 규칙). 이전 시트의 어긋난 표기도 이 규칙으로 맞춘다."""
    if case == "기타":
        return "맞는 사건 없음"
    if fit == "맞는 사건 없음":
        return "억지로 넣음"
    return fit or "(미기록)"


def load_strata(out):
    """gold_strata.csv -> {dialog_id: (층, 가중치)}. 없으면 빈 dict."""
    p = os.path.join(out, "gold_strata.csv")
    if not os.path.exists(p):
        return {}
    st = pd.read_csv(p, dtype={"dialog_id": str})
    return {d: (s, float(w)) for d, s, w in zip(st["dialog_id"], st["층"], st["가중치"])}


def coverage_lines(raters, strata):
    """사건 목록 커버리지 (실현방안 11-5 ①). 가중 비율은 층 가중치로 모집단 비율을 되돌린 값."""
    humans = [k for k in raters if k.startswith("사람") and any(v["적합도"] != "(미기록)" for v in raters[k].values())]
    if not humans:
        return []
    lines = ["\n## 사건 목록 커버리지 (사건 적합도)\n",
             "목표: 딱 맞음 85% 이상, 맞는 사건 없음 5% 이하. 사건이 `기타`면 `맞는 사건 없음`으로 센다.\n",
             "| 라벨러 | n | " + " | ".join(FITS) + " | 딱 맞음 (가중) |", "|---" * (len(FITS) + 3) + "|"]
    for h in humans:
        recs = raters[h]
        n = len(recs)
        cnt = {f: sum(v["적합도"] == f for v in recs.values()) for f in FITS}
        w = {d: strata.get(d, ("", 1.0))[1] for d in recs}
        wfit = sum(w[d] for d, v in recs.items() if v["적합도"] == "딱 맞음") / sum(w.values())
        lines.append(f"| {h} | {n} | " + " | ".join(f"{cnt[f]} ({cnt[f] / n:.0%})" for f in FITS) + f" | {wfit:.0%} |")
    if strata:
        lines += ["\n층별 딱 맞음 비율 (T 토픽 소속 / N 토픽 -1 가까움·경계 / F 토픽 -1 멂)\n",
                  "| 라벨러 | T | N | F |", "|---|---|---|---|"]
        for h in humans:
            cells = []
            for s in "TNF":
                ids = [d for d in raters[h] if strata.get(d, ("",))[0] == s]
                ok = sum(raters[h][d]["적합도"] == "딱 맞음" for d in ids)
                cells.append(f"{ok}/{len(ids)}" if ids else "-")
            lines.append(f"| {h} | " + " | ".join(cells) + " |")
    models = [m for m in raters if not m.startswith("사람")]
    if models:
        lines.append("\n모델 `기타` 비율: " + ", ".join(
            f"{m} {sum(v['사건'] == '기타' for v in raters[m].values())}/{len(raters[m])}" for m in models))
    return lines


def collect_raters(out, lookup, label_paths):
    """{평가자: {dialog_id: {축: 값, '서류': set}}}. 예제 대화는 뺀다."""
    ex_path = os.path.join(out, "gold_example_ids.txt")
    excluded = set(open(ex_path, encoding="utf-8").read().split()) if os.path.exists(ex_path) else set()
    raters = {}
    for r in ("A", "B"):
        g = read_gold(os.path.join(out, f"gold_{r}.csv"))
        if g is not None:
            raters[f"사람{r}"] = {
                did: {"해결경로": row["해결경로"].strip(), "UI문제유형": row["UI문제유형"].strip(),
                      "사건": row["사건"].strip(), "서류": doc_set(row["서류"].split(";"), lookup),
                      "적합도": norm_fit(row["사건"].strip(), row.get("사건적합도", "").strip())}
                for did, row in g.iterrows() if did not in excluded}
    for p in label_paths:
        name = os.path.basename(p)[len("labels_"):-len(".jsonl")]
        raters[name] = {did: {"해결경로": l["해결경로"], "UI문제유형": l["UI문제유형"], "사건": l["사건"],
                              "서류": doc_set([d for c in l["조건별_서류"] for d in c["서류"]], lookup)}
                        for did, l in S.read_labels(p).items() if did not in excluded}
    return raters


def write_report(raters, axes, route_codes, title, report_path, dis_path, strata=None):
    humans = [k for k in raters if k.startswith("사람")]
    pairs = [(h1, h2) for i, h1 in enumerate(humans) for h2 in humans[i + 1:]]
    pairs += [(h, m) for h in humans for m in raters if not m.startswith("사람")]

    lines = [f"# 6단계 품질 검증 — {title}\n",
             "카파 기준: 0.7 이상 충분, 0.4~0.7 보통 (코드북 정의 보완), 0.4 미만 낮음 (축 재설계).",
             "라벨링 예제(gold_example_ids.txt)로 공개한 대화는 계산에서 뺐습니다.\n",
             "## 분류 일치도 (코헨 카파)\n", "| 비교 | 축 | n | 일치율 | 카파 | 판정 |", "|---|---|---|---|---|---|"]
    dis = []
    for x, y in pairs:
        common_ids = sorted(set(raters[x]) & set(raters[y]))
        if not common_ids:
            continue
        for axis in axes:
            xs = [raters[x][d][axis] for d in common_ids]
            ys = [raters[y][d][axis] for d in common_ids]
            lines.append(kappa_line(f"{x} vs {y}", axis, xs, ys))
            dis += [{"비교": f"{x} vs {y}", "축": axis, "dialog_id": d, x: u, y: v}
                    for d, u, v in zip(common_ids, xs, ys) if u != v]

    lines += ["\n## 서류 추출 (사람 = 정답)\n", "| 정답 | 예측 | n | 정밀도 | 재현율 | F1 |", "|---|---|---|---|---|---|"]
    for x, y in pairs:
        common_ids = sorted(set(raters[x]) & set(raters[y]))
        if not common_ids:
            continue
        p, r, f = prf([raters[x][d]["서류"] for d in common_ids], [raters[y][d]["서류"] for d in common_ids])
        lines.append(f"| {x} | {y} | {len(common_ids)} | {p:.0%} | {r:.0%} | {f:.2f} |")

    # 첫 사람 vs 첫 모델의 해결경로 혼동행렬
    models = [m for m in raters if not m.startswith("사람")]
    if humans and models:
        h, m = humans[0], models[0]
        ids = sorted(set(raters[h]) & set(raters[m]))
        cm = confusion_matrix([raters[h][d]["해결경로"] for d in ids], [raters[m][d]["해결경로"] for d in ids],
                              labels=route_codes)
        lines += [f"\n## 해결경로 혼동행렬 (행: {h}, 열: {m})\n", "| | " + " | ".join(route_codes) + " |",
                  "|---" * (len(route_codes) + 1) + "|"]
        lines += [f"| {route_codes[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cm)]

    lines += coverage_lines(raters, strata or {})
    lines.append(f"\n불일치 사례는 `{os.path.basename(dis_path)}`에 있습니다. "
                 "반복되는 불일치는 codebook.json 의 정의·포함·제외 기준을 고친 뒤 다시 라벨링합니다.")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame(dis).to_csv(dis_path, index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", help="카테고리 1개 (--pool 과 함께 쓰지 않는다)")
    ap.add_argument("--pool", nargs="+", help="합쳐서 볼 카테고리들 (예: '사고 및 보상' '상품 가입' '이체출금' '잔고')")
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--labels", nargs="*", default=None, help="비교할 labels_*.jsonl (기본: 가장 최근 것)")
    ap.add_argument("--tag", default="", help="--pool: 카테고리마다 labels_<tag>.jsonl 을 쓴다 (기본: 카테고리별 가장 최근 것)")
    a = ap.parse_args()
    C.setup_stdout()
    if bool(a.category) == bool(a.pool):
        raise SystemExit("[s6] --category 또는 --pool 중 하나만 지정하세요.")
    lookup = C.load_doc_synonyms()

    if a.category:
        out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
        cb = C.load_codebook(out)
        raters = collect_raters(out, lookup, a.labels or [C.latest_labels(out)])
        if not any(k.startswith("사람") for k in raters):
            raise SystemExit("[s6] 채워진 gold_A.csv / gold_B.csv 가 없습니다.")
        axes = ["해결경로", "UI문제유형"] + (["사건"] if S.case_values(cb) else [])
        report = os.path.join(out, "agree_report.md")
        write_report(raters, axes, S.codes(cb, "해결경로"), os.path.basename(out), report,
                     os.path.join(out, "agree_disagreements.csv"), load_strata(out))
    else:
        pooled, cats, route_codes, strata = {}, [], None, {}
        for c in a.pool:
            out = C.out_dir_for(C.resolve_json(c, a.data_dir), a.out_root)
            cb = C.load_codebook(out)
            codes = S.codes(cb, "해결경로")
            if route_codes and codes != route_codes:
                raise SystemExit(f"[s6] {os.path.basename(out)} 의 해결경로 코드가 다른 카테고리와 다릅니다. 코드북을 맞춘 뒤 합치세요.")
            route_codes = codes
            path = os.path.join(out, f"labels_{a.tag}.jsonl") if a.tag else C.latest_labels(out)
            raters = collect_raters(out, lookup, [path])
            strata.update(load_strata(out))
            # 모델 이름은 카테고리마다 같아야 합쳐진다 → 'LLM' 으로 통일
            for name, recs in raters.items():
                pooled.setdefault(name if name.startswith("사람") else "LLM", {}).update(recs)
            cats.append(f"{os.path.basename(out)}({len(raters.get('사람A', {}))})")
        if not any(k.startswith("사람") for k in pooled):
            raise SystemExit("[s6] 채워진 gold_A.csv / gold_B.csv 가 없습니다.")
        report = os.path.join(a.out_root, "agree_report_pooled.md")
        write_report(pooled, ["해결경로", "UI문제유형"], route_codes, "카테고리 합산: " + ", ".join(cats), report,
                     os.path.join(a.out_root, "agree_disagreements_pooled.csv"), strata)
        raters = pooled
    print(f"[s6] raters={list(raters)} -> {report}")


if __name__ == "__main__":
    main()
