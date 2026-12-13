"""4단계: 코드북 준비 + 골드표본 추출.

  init  out_dir/codebook.json 을 기본 코드북으로 만들고, 사건 목록을 정할 재료(case_candidates.md)를 쓴다.
  gold  층화추출한 골드표본으로 라벨러 2명용 시트(gold_A.csv, gold_B.csv)와 가이드(gold_guide.md)를 만든다.

라벨러 작업물을 지우지 않도록, 이미 있는 codebook.json / gold_*.csv 는 --force 없이는 덮어쓰지 않는다.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import common as C
import schema as S

GOLD_COLS = ["dialog_id", "transcript", "사건", "해결경로", "UI문제유형", "서류", "메모"]


def cmd_init(a, out):
    cb_path = os.path.join(out, "codebook.json")
    if os.path.exists(cb_path) and not a.force:
        print(f"[s4] codebook.json 이 이미 있어 그대로 둡니다: {cb_path}")
    else:
        with open(os.path.join(C.SKILL_DIR, "references", "codebook_default.json"), encoding="utf-8") as f:
            cb = json.load(f)
        cb["category"] = os.path.basename(out).replace("_", " ")
        with open(cb_path, "w", encoding="utf-8") as f:
            json.dump(cb, f, ensure_ascii=False, indent=2)
        print(f"[s4] codebook.json 생성: {cb_path}")

    df = C.load_dialogs(out)
    lines = [f"# 사건 목록 후보 — {os.path.basename(out)}\n",
             "codebook.json 의 `사건_목록`을 20~40개로 채우기 위한 재료입니다. "
             "토픽과 의도를 사용자 관점의 '사건'(예: 통장 분실, 실손보험 청구)으로 묶어 이름을 붙이세요.\n"]
    ti = os.path.join(out, "topic_info.csv")
    if os.path.exists(ti):
        lines.append("## BERTopic 토픽\n\n| 토픽 | 대화 | 상위 단어 | 상위 의도 | 예시 |\n|---|---|---|---|---|")
        for _, r in pd.read_csv(ti, dtype=str).fillna("").iterrows():
            ex = " / ".join(r["examples"].split(" | ")[:3])
            lines.append(f"| {r['topic']} | {r['n_dialogs']} | {r['top_words']} | {r['top_intents']} | {ex} |")
    lines.append("\n## 정규화 의도 상위 60\n\n| 의도 | 대화 | 첫 고객발화 예시 |\n|---|---|---|")
    for intent, n in df["intent_norm"].value_counts().head(60).items():
        ex = df.loc[df["intent_norm"] == intent, "first_customer"].drop_duplicates().head(2).tolist()
        lines.append(f"| {intent or '(없음)'} | {n} | {' / '.join(ex)} |")
    with open(os.path.join(out, "case_candidates.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[s4] case_candidates.md -> {out}")


def stratified(df, n, key, seed):
    """비례 배분 층화추출. 층마다 최소 1건."""
    rng = np.random.default_rng(seed)
    sizes = df[key].value_counts()
    alloc = np.maximum(1, np.floor(sizes / sizes.sum() * n)).astype(int)
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    rest = (sizes / sizes.sum() * n - alloc).sort_values(ascending=False)
    for k in rest.index[: max(0, n - alloc.sum())]:
        alloc[k] += 1
    picks = []
    for k, m in alloc.items():
        ids = df.index[df[key] == k].to_numpy()
        picks.extend(rng.choice(ids, size=min(m, len(ids)), replace=False))
    return df.loc[sorted(picks)]


def cmd_gold(a, out):
    targets = [os.path.join(out, f"gold_{r}.csv") for r in ("A", "B")]
    if any(os.path.exists(p) for p in targets) and not a.force:
        raise SystemExit("[s4] gold_A.csv / gold_B.csv 가 이미 있습니다. 라벨 작업을 지우지 않도록 멈춥니다 (--force 로 덮어쓰기).")
    cb = C.load_codebook(out)
    df = C.load_dialogs(out)
    if "dup_rep" in df:
        df = df[df["dup_rep"] == "1"]
    key = "topic" if "topic" in df and df["topic"].ne("").all() else "intent_norm"
    g = stratified(df.reset_index(drop=True), a.n, key, a.seed)
    sheet = g[["dialog_id", "transcript"]].copy()
    for c in GOLD_COLS[2:]:
        sheet[c] = ""
    for p in targets:
        sheet[GOLD_COLS].to_csv(p, index=False, encoding="utf-8-sig")
    g["dialog_id"].to_csv(os.path.join(out, "gold_ids.txt"), index=False, header=False)

    guide = [f"# 골드표본 라벨링 가이드 — {os.path.basename(out)}\n",
             f"- 표본 {len(g)}건 (층화 기준: `{key}`, 거의 중복 대화는 대표 1건만)",
             "- 두 사람이 **서로 보지 않고** 각자 `gold_A.csv`, `gold_B.csv`를 채웁니다.",
             "- `서류` 칸에는 상담사가 말한 서류를 `;`로 구분해 씁니다 (조건 구분 없이). 예: `신분증; 거래인감; 위임장`",
             "- 다 채우면 `s6_agree.py`로 카파와 정밀도·재현율을 계산합니다.\n",
             "## 허용값\n"]
    cases = S.case_values(cb)
    guide.append("- 사건: " + (", ".join(cases) if cases else "(사건 목록 미정 — 자유 기재)"))
    for axis in ("해결경로", "UI문제유형"):
        guide.append(f"\n### {axis}\n")
        for v in cb[axis]:
            extra = "".join(f" / {k}: {v[k]}" for k in ("포함", "제외") if v.get(k))
            guide.append(f"- `{v['code']}` — {v['정의']}{extra}")
    with open(os.path.join(out, "gold_guide.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(guide) + "\n")
    print(f"[s4] gold {len(g)}건 (strata={key}) -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "gold"])
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    C.setup_stdout()
    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    {"init": cmd_init, "gold": cmd_gold}[a.cmd](a, out)


if __name__ == "__main__":
    main()
