"""4단계: 코드북 준비 + 골드표본 추출.

  init  out_dir/codebook.json 을 기본 코드북으로 만들고, 사건 목록을 정할 재료(case_candidates.md)를 쓴다.
  gold  층화추출한 골드표본으로 라벨러 2명용 시트(gold_A.csv, gold_B.csv)와 가이드(gold_guide.md)를 만든다.
  guide 코드북을 고친 뒤 표본은 그대로 두고 gold_guide.md 만 다시 쓴다.

라벨러 작업물을 지우지 않도록, 이미 있는 codebook.json / gold_*.csv 는 --force 없이는 덮어쓰지 않는다.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import common as C
import schema as S

GOLD_COLS = ["dialog_id", "transcript", "사건", "해결경로", "UI문제유형", "서류", "사건적합도", "제안사건명", "메모"]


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


def largest_remainder(sizes, n):
    """비례 배분 (최대잉여). 최소 1건 규칙은 두지 않는다 — 작은 층이 많으면 표본이 그쪽으로 쏠리기 때문."""
    raw = sizes / sizes.sum() * n
    alloc = np.floor(raw).astype(int)
    for k in (raw - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[k] += 1
    return alloc


def topic_strata(out, df):
    """층 T(토픽 소속) / N(토픽 -1, 가까움·경계) / F(토픽 -1, 멂). 실현방안 11-3.

    토픽 중심 = 구성원 임베딩 평균. 멂 = 가장 가까운 중심 유사도가 구성원 자기 중심 유사도의 하위 10% 미만.
    """
    tp = pd.read_csv(os.path.join(out, "dialog_topics.csv"))
    emb = np.load(os.path.join(out, "embeddings.npy"))
    t = tp["topic"].to_numpy()
    topics = sorted(set(t) - {-1})
    cent = np.stack([emb[t == k].mean(0) for k in topics])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    sims = emb @ cent.T
    member = t != -1
    own = sims[member, [topics.index(k) for k in t[member]]]
    p10 = np.percentile(own, 10)
    best = sims.max(1)
    st = pd.DataFrame({"dialog_id": tp["dialog_id"].astype(str),
                       "층": np.where(member, "T", np.where(best >= p10, "N", "F")),
                       "near_topic": np.array(topics)[sims.argmax(1)], "유사도": best.round(3)})
    return df.merge(st, on="dialog_id", how="left"), p10


def cmd_gold(a, out):
    targets = [os.path.join(out, f"gold_{r}.csv") for r in ("A", "B")]
    if any(os.path.exists(p) for p in targets) and not a.force:
        raise SystemExit("[s4] gold_A.csv / gold_B.csv 가 이미 있습니다. 라벨 작업을 지우지 않도록 멈춥니다 (--force 로 덮어쓰기).")
    cb = C.load_codebook(out)
    df = C.load_dialogs(out)
    if "dup_rep" in df:
        df = df[df["dup_rep"] == "1"]
    # 라벨링 예제(gold_examples.md)로 답을 공개한 대화는 표본에서 뺀다
    ex_path = os.path.join(out, "gold_example_ids.txt")
    excluded = set(open(ex_path, encoding="utf-8").read().split()) if os.path.exists(ex_path) else set()
    df = df[~df["dialog_id"].isin(excluded)].reset_index(drop=True)
    rng = np.random.default_rng(a.seed)

    if os.path.exists(os.path.join(out, "embeddings.npy")) and "topic" in df and df["topic"].ne("").all():
        # 층 T/N/F: F(먼 -1)는 최소 a.far_min 건 보장, N 비례, T는 토픽별 비례 (실현방안 11-5 ②)
        df, p10 = topic_strata(out, df)
        share = df["층"].value_counts()
        nF = min(int(share.get("F", 0)), max(a.far_min, round(a.n * share.get("F", 0) / len(df))))
        nN = round(a.n * share.get("N", 0) / len(df))
        df["cell"] = np.where(df["층"] == "T", "T" + df["topic"], df["층"])
        alloc = largest_remainder(df[df["층"] == "T"]["cell"].value_counts(), a.n - nF - nN).to_dict()
        alloc.update({"N": nN, "F": nF})
        key = f"층 T/N/F (멂 기준선 {p10:.3f}, 멂 최소 {a.far_min}건)"
    else:
        key = "intent_norm"
        df["cell"] = df[key]
        alloc = largest_remainder(df["cell"].value_counts(), a.n).to_dict()
    picks = []
    for c, m in sorted(alloc.items()):
        if m:
            picks += list(rng.choice(df.index[df["cell"] == c].to_numpy(), size=m, replace=False))
    g = df.loc[rng.permutation(picks)]  # 순서도 무작위 (ID 순이면 같은 수집 묶음이 몰린다)

    sheet = g[["dialog_id", "transcript"]].copy()
    for c in GOLD_COLS[2:]:
        sheet[c] = ""
    for p in targets:
        sheet[GOLD_COLS].to_csv(p, index=False, encoding="utf-8-sig")
    g["dialog_id"].to_csv(os.path.join(out, "gold_ids.txt"), index=False, header=False)
    if "층" in g:
        # 가중치 = 모집단 비율 / 표본 비율. 분포 추정용이고 카파에는 쓰지 않는다
        pop_share, smp_share = df["층"].value_counts(normalize=True), g["층"].value_counts(normalize=True)
        g = g.assign(가중치=g["층"].map(lambda s: round(pop_share[s] / smp_share[s], 3)))
        g[["dialog_id", "층", "topic", "near_topic", "유사도", "가중치"]].to_csv(
            os.path.join(out, "gold_strata.csv"), index=False, encoding="utf-8-sig")
    write_guide(out, cb, len(g), len(excluded), a.far_min)
    print(f"[s4] gold {len(g)}건 (strata={key}) -> {out}")


def write_guide(out, cb, n, n_excluded, far_min):
    """gold_guide.md. 코드북을 고친 뒤에는 `guide` 명령으로 표본은 그대로 두고 가이드만 다시 쓴다."""
    st_path = os.path.join(out, "gold_strata.csv")
    guide = [f"# 골드표본 라벨링 가이드 — {os.path.basename(out)} (코드북 v{cb.get('version', '?')})\n",
             f"- 표본 {n}건 (거의 중복 대화는 대표 1건만, 예제 대화 {n_excluded}건 제외)"]
    if os.path.exists(st_path):
        cnt = pd.read_csv(st_path)["층"].value_counts()
        guide += [f"  - 토픽 소속 {cnt.get('T', 0)} / 토픽 -1(가까움·경계) {cnt.get('N', 0)} / "
                  f"토픽 -1(멂, 최소 {far_min}건 보장) {cnt.get('F', 0)}건, 순서는 무작위",
                  "  - 대화별 층과 가중치는 `gold_strata.csv`에 있습니다. "
                  "**라벨링이 끝날 때까지 열어 보지 마세요** (판단에 영향을 줄 수 있음)"]
    guide += ["- 두 사람이 **서로 보지 않고** 각자 `gold_A.csv`, `gold_B.csv`를 채웁니다.",
              "- `사건적합도`: 사건 목록에 이 대화에 맞는 사건이 있었는지 표시합니다. "
              "`딱 맞음` / `억지로 넣음`(가장 가까운 사건을 골랐지만 일부만 맞음) / `맞는 사건 없음`(사건을 `기타`로 고름). "
              "**`기타`를 골랐으면 항상 `맞는 사건 없음`**입니다. 억지·없음이면 `제안사건명`에 어울리는 사건명을 적습니다. "
              "사건 목록 커버리지(목표: 딱 맞음 85% 이상)를 재는 데 씁니다.",
              "- 검토 화면 `gold_review.html`을 쓰면 블라인드 라벨을 먼저 저장한 뒤 Claude 1차 라벨과 대조할 수 있습니다 (`s5b_review.py`로 생성).",
              "- `서류` 칸에는 상담사가 말한 서류를 **빠짐없이** `;`로 구분해 씁니다 (조건 구분 없이, 인증 수단 제외). "
              "예: `신분증; 거래인감; 위임장`. 검토 화면의 `+ 서류명` 버튼을 쓰면 빠뜨리기 어렵습니다.",
              "- 다 채우면 `s6_agree.py`로 카파와 정밀도·재현율을 계산합니다.\n",
              "## 허용값\n"]
    cases = S.case_values(cb)
    guide.append("- 사건: " + (", ".join(cases) if cases else "(사건 목록 미정 — 자유 기재)"))
    if cb.get("사건_규칙"):
        guide.append("\n### 사건 고르는 규칙\n")
        guide += [f"- {r}" for r in cb["사건_규칙"]]
    for axis in ("해결경로", "UI문제유형"):
        guide.append(f"\n### {axis}\n")
        for v in cb[axis]:
            extra = "".join(f" / {k}: {v[k]}" for k in ("포함", "제외") if v.get(k))
            guide.append(f"- `{v['code']}` — {v['정의']}{extra}")
    with open(os.path.join(out, "gold_guide.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(guide) + "\n")


def cmd_guide(a, out):
    ids = open(os.path.join(out, "gold_ids.txt"), encoding="utf-8").read().split()
    ex_path = os.path.join(out, "gold_example_ids.txt")
    n_ex = len(open(ex_path, encoding="utf-8").read().split()) if os.path.exists(ex_path) else 0
    write_guide(out, C.load_codebook(out), len(ids), n_ex, a.far_min)
    print(f"[s4] gold_guide.md 다시 씀 (표본 {len(ids)}건 그대로) -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "gold", "guide"])
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--n", type=int, default=50, help="카테고리당 골드표본 수. 해결경로·UI문제유형 카파는 s6 --pool 로 카테고리를 합쳐 본다")
    ap.add_argument("--far-min", type=int, default=5, help="토픽 -1 중 먼 대화(새 사건 후보) 최소 건수")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    C.setup_stdout()
    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    {"init": cmd_init, "gold": cmd_gold, "guide": cmd_guide}[a.cmd](a, out)


if __name__ == "__main__":
    main()
