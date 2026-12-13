"""6단계: 품질 검증. 골드표본(사람 A, B)과 LLM 라벨을 비교한다.

- 분류 (해결경로, UI문제유형, 사건): 코헨 카파 + 단순 일치율
- 서류 추출: 정밀도·재현율·F1 (서류명은 references/doc_synonyms.json 으로 정규화)
산출물: agree_report.md, agree_disagreements.csv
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--labels", nargs="*", default=None, help="비교할 labels_*.jsonl (기본: 가장 최근 것)")
    a = ap.parse_args()
    C.setup_stdout()

    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    cb = C.load_codebook(out)
    lookup = C.load_doc_synonyms()
    raters = {}
    for r in ("A", "B"):
        g = read_gold(os.path.join(out, f"gold_{r}.csv"))
        if g is not None:
            raters[f"사람{r}"] = {
                did: {"해결경로": row["해결경로"].strip(), "UI문제유형": row["UI문제유형"].strip(),
                      "사건": row["사건"].strip(), "서류": doc_set(row["서류"].split(";"), lookup)}
                for did, row in g.iterrows()}
    if not raters:
        raise SystemExit("[s6] 채워진 gold_A.csv / gold_B.csv 가 없습니다.")
    for p in (a.labels or [C.latest_labels(out)]):
        name = os.path.basename(p)[len("labels_"):-len(".jsonl")]
        raters[name] = {did: {"해결경로": l["해결경로"], "UI문제유형": l["UI문제유형"], "사건": l["사건"],
                              "서류": doc_set([d for c in l["조건별_서류"] for d in c["서류"]], lookup)}
                        for did, l in S.read_labels(p).items()}

    axes = ["해결경로", "UI문제유형"] + (["사건"] if S.case_values(cb) else [])
    humans = [k for k in raters if k.startswith("사람")]
    pairs = [(h1, h2) for i, h1 in enumerate(humans) for h2 in humans[i + 1:]]
    pairs += [(h, m) for h in humans for m in raters if not m.startswith("사람")]

    lines = [f"# 6단계 품질 검증 — {os.path.basename(out)}\n",
             "카파 기준: 0.7 이상 충분, 0.4~0.7 보통 (코드북 정의 보완), 0.4 미만 낮음 (축 재설계).\n",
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
        labs = [c for c in S.codes(cb, "해결경로")]
        cm = confusion_matrix([raters[h][d]["해결경로"] for d in ids], [raters[m][d]["해결경로"] for d in ids], labels=labs)
        lines += [f"\n## 해결경로 혼동행렬 (행: {h}, 열: {m})\n", "| | " + " | ".join(labs) + " |", "|---" * (len(labs) + 1) + "|"]
        lines += [f"| {labs[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cm)]

    lines.append("\n불일치 사례는 `agree_disagreements.csv`에 있습니다. 반복되는 불일치는 codebook.json 의 정의·포함·제외 기준을 고친 뒤 다시 라벨링합니다.")
    with open(os.path.join(out, "agree_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame(dis).to_csv(os.path.join(out, "agree_disagreements.csv"), index=False, encoding="utf-8-sig")
    print(f"[s6] raters={list(raters)} -> {os.path.join(out, 'agree_report.md')}")


if __name__ == "__main__":
    main()
