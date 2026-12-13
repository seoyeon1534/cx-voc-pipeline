"""1단계: 발화 단위 JSON -> 대화 단위 테이블.

산출물 (out_dir):
  dialogs.csv      대화 1행. 첫 실질 고객발화, 고객/상담사 텍스트, 전체 대화, 키워드 신호
  utterances.csv   발화 1행 (정렬, 노이즈 표시)
  s1_summary.md    기본 통계
"""
import argparse
import csv
import os
import re
import statistics
from collections import Counter

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, help="예: '사고 및 보상 문의' (부분 일치)")
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    a = ap.parse_args()
    C.setup_stdout()

    src = C.resolve_json(a.category, a.data_dir)
    out = C.out_dir_for(src, a.out_root)
    cat = C.category_of(src)
    D = C.group_dialogs(C.load_utterances(src))

    dialogs, utts_out = [], []
    first_counter = Counter()
    for did, utts in D.items():
        for u in utts:
            u["노이즈"] = int(C.is_noise(u["발화"]))
            # 고객 발화는 앞말(인사·통화 잡담·신원 답변 등)을 잘라 낸 '정제발화'를 쓴다. 다 잘리면 노이즈
            u["정제발화"] = u["발화"]
            if u["화자"] == "고객" and not u["노이즈"]:
                u["정제발화"], _ = C.strip_preamble(u["발화"])
                u["노이즈"] = int(not u["정제발화"])
        cust = [u for u in utts if u["화자"] == "고객" and not u["노이즈"]]
        agent = [u for u in utts if u["화자"] == "상담사" and not u["노이즈"]]
        first = cust[0]["정제발화"] if cust else ""
        first2 = " ".join(u["정제발화"] for u in cust[:2])
        intent_raw, intent_norm = C.dialog_intent(utts)
        agent_text = " ".join(u["발화"] for u in agent)
        row = {
            "dialog_id": did,
            "category": cat,
            "n_turns": len(utts),
            "intent_raw": intent_raw,
            "intent_norm": intent_norm,
            "first_customer": first,
            "first2_customer": first2,
            "customer_text": " ".join(u["정제발화"] for u in cust),
            "agent_text": agent_text,
            "transcript": C.transcript(utts),
        }
        both_text = row["customer_text"] + " " + agent_text
        for k, pat in C.SIGNALS.items():
            target = both_text if k in ("sig_error", "sig_auth") else agent_text
            row[k] = int(bool(re.search(pat, target)))
        key = re.sub(r"\W+", "", first)
        first_counter[key] += 1
        row["_first_key"] = key
        dialogs.append(row)
        for u in utts:
            utts_out.append({
                "dialog_id": did, "문장번호": u["문장번호"], "화자": u["화자"], "QA": u["QA"],
                "발화": u["발화"], "정제발화": u["정제발화"], "노이즈": u["노이즈"], "고객의도": u["고객의도"],
                "상담사의도": u["상담사의도"], "개체명": u.get("개체명", ""), "용어사전": u.get("용어사전", ""),
            })

    for row in dialogs:
        row["first_exact_dup_n"] = first_counter[row.pop("_first_key")]

    cols = list(dialogs[0].keys())
    with open(os.path.join(out, "dialogs.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(dialogs)
    with open(os.path.join(out, "utterances.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(utts_out[0].keys()))
        w.writeheader()
        w.writerows(utts_out)

    n = len(dialogs)
    lens = [d["n_turns"] for d in dialogs]
    intents = Counter(d["intent_norm"] for d in dialogs)
    sig = {k: sum(d[k] for d in dialogs) for k in C.SIGNALS}
    with open(os.path.join(out, "s1_summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# 1단계 요약 — {cat}\n\n")
        f.write(f"- 원본: `{src}`\n- 대화 {n}건, 발화 {len(utts_out)}개, 노이즈 발화 {sum(u['노이즈'] for u in utts_out)}개\n")
        f.write(f"- 턴 수 중앙값 {statistics.median(lens)}, 20턴 비율 {sum(l == 20 for l in lens) / n:.0%}\n")
        f.write(f"- 첫 고객발화가 다른 대화와 완전히 같은 대화: {sum(d['first_exact_dup_n'] > 1 for d in dialogs)}건\n")
        f.write(f"- 정규화 의도 {len(intents)}종 (원본 {len(set(d['intent_raw'] for d in dialogs))}종)\n\n")
        f.write("## 키워드 신호 (상담사 발화 기준, 오류·인증은 양쪽)\n\n| 신호 | 대화 수 | 비율 |\n|---|---|---|\n")
        for k, v in sig.items():
            f.write(f"| {k} | {v} | {v / n:.0%} |\n")
        f.write("\n## 정규화 의도 상위 30\n\n| 의도 | 대화 수 |\n|---|---|\n")
        for k, v in intents.most_common(30):
            f.write(f"| {k or '(없음)'} | {v} |\n")
    print(f"[s1] {n} dialogs -> {out}")


if __name__ == "__main__":
    main()
