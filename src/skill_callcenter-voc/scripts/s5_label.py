"""5단계: LLM 라벨링 (방안 A 분류 + 방안 B 추출). 백엔드 3가지, 결과는 모두 out_dir/labels_<tag>.jsonl.

  prepare    Claude Code가 직접 라벨링할 작업 묶음(label_queue/<tag>/chunk_NNN.md)을 만든다. API 키 불필요.
  collect    Claude Code가 쓴 chunk_NNN.out.jsonl 을 검증해 labels_<tag>.jsonl 로 합친다.
  estimate   Anthropic API 비용 추정 (count_tokens로 표본 20건 측정).
  anthropic  Anthropic Message Batches API로 제출 (50% 할인). --wait 이면 끝날 때까지 기다렸다 받아온다.
  fetch      제출해 둔 배치 결과를 받아온다.
  vllm       로컬 오픈소스 LLM (코랩 T4 등 GPU). JSON 스키마로 출력을 강제한다.

이미 라벨이 있는 대화는 건너뛰므로, 중간에 끊겨도 같은 명령을 다시 실행하면 이어서 한다.
"""
import argparse
import glob
import json
import os
import re
import time

import common as C
import schema as S

# 공개 가격표 기준 (USD / 1M tokens, 2026-10 확인). 실제 청구 전 최신 가격을 확인할 것.
PRICES = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}


def select_rows(a, out):
    df = C.load_dialogs(out)
    if a.subset == "gold":
        p = os.path.join(out, "gold_ids.txt")
        if not os.path.exists(p):
            raise SystemExit("gold_ids.txt 가 없습니다. s4_codebook_gold.py gold 를 먼저 실행하세요.")
        ids = set(open(p, encoding="utf-8").read().split())
        df = df[df["dialog_id"].isin(ids)]
    elif a.subset == "unique" and "dup_rep" in df:
        df = df[df["dup_rep"] == "1"]
    if a.grep:
        df = df[df["intent_norm"].str.contains(a.grep) | df["first2_customer"].str.contains(a.grep)]
    if a.limit and a.limit < len(df):
        df = df.sample(a.limit, random_state=42).sort_values("dialog_id")
    return df.to_dict("records")


def labels_path(out, tag):
    return os.path.join(out, f"labels_{tag}.jsonl")


def pending(rows, path):
    done = {r["dialog_id"] for r in C.read_jsonl(path) if r.get("label")}
    return [r for r in rows if r["dialog_id"] not in done]


def record(dialog_id, tag, model, raw, cb):
    label, errs = S.validate(raw, cb)
    rec = {"dialog_id": dialog_id, "backend": tag, "model": model, "label": label, "errors": errs}
    if label is None:
        rec["raw"] = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    return rec


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


# ---------------- Claude Code ----------------
def cmd_prepare(a, out, cb, rows):
    qdir = os.path.join(out, "label_queue", a.tag)
    os.makedirs(qdir, exist_ok=True)
    rows = pending(rows, labels_path(out, a.tag))
    schema = json.dumps(S.build_schema(cb), ensure_ascii=False)
    line_fmt = '{"dialog_id": "<대화ID>", "label": { ...스키마에 맞는 객체... }'
    line_fmt += ', "reason": {...}}' if a.with_reason else "}"
    for i, ch in enumerate(chunks(rows, a.chunk), 1):
        name = f"chunk_{i:03d}"
        body = [f"# 라벨링 작업 {name} ({len(ch)}건)\n",
                f"아래 대화마다 JSON 한 줄을 `{name}.out.jsonl` 에 씁니다 (이 파일과 같은 폴더).",
                f"한 줄 형식: {line_fmt}\n",
                "## 지침\n", S.build_system_prompt(cb), "\n## JSON 스키마\n", schema]
        if a.with_reason:
            body += ["\n## reason (검토 화면용 판단 이유)\n", S.REASON_GUIDE]
        body.append("\n## 대화\n")
        for r in ch:
            body.append(f"\n---\n{S.build_user_prompt(r)}\n")
        with open(os.path.join(qdir, f"{name}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(body))
    print(f"[s5] {len(rows)}건 -> {qdir} (chunk {a.chunk}건씩)")


def cmd_collect(a, out, cb, rows):
    qdir = os.path.join(out, "label_queue", a.tag)
    recs, bad = {}, 0
    for p in sorted(glob.glob(os.path.join(qdir, "chunk_*.out.jsonl"))):
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            recs[o["dialog_id"]] = record(o["dialog_id"], a.tag, "claude-code", o.get("label"), cb)
    C.write_jsonl(labels_path(out, a.tag), recs.values())
    n_err = sum(1 for r in recs.values() if r["errors"])
    print(f"[s5] collect {len(recs)}건 (값 보정 {n_err}건, 파싱 실패 줄 {bad}) -> {labels_path(out, a.tag)}")


# ---------------- Anthropic API ----------------
def api_request_parts(cb):
    system = [{"type": "text", "text": S.build_system_prompt(cb), "cache_control": {"type": "ephemeral"}}]
    fmt = {"type": "json_schema", "schema": S.build_schema(cb)}
    return system, fmt


def cmd_estimate(a, out, cb, rows):
    import anthropic
    client = anthropic.Anthropic()
    system, _ = api_request_parts(cb)
    sample = rows[:20]
    toks = [client.messages.count_tokens(model=a.model, system=system,
                                         messages=[{"role": "user", "content": S.build_user_prompt(r)}]).input_tokens
            for r in sample]
    avg_in = sum(toks) / len(toks)
    n = len(pending(rows, labels_path(out, a.tag)))
    print(f"[s5] 대상 {n}건, 요청당 입력 약 {avg_in:.0f} 토큰, 출력 가정 {a.assume_out} 토큰 (생각 포함)")
    for m, (pin, pout) in PRICES.items():
        cost = n * (avg_in * pin + a.assume_out * pout) / 1e6 * 0.5
        print(f"  {m:20s} 배치(50% 할인) 약 ${cost:,.1f}  (시스템 프롬프트 캐시 적중 시 더 낮음)")


def cmd_anthropic(a, out, cb, rows):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    system, fmt = api_request_parts(cb)
    rows = [r for r in pending(rows, labels_path(out, a.tag)) if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", r["dialog_id"])]
    state_path = os.path.join(out, "anthropic_batches.json")
    state = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else []
    for ch in chunks(rows, a.batch_size):
        reqs = [Request(custom_id=r["dialog_id"], params=MessageCreateParamsNonStreaming(
            model=a.model, max_tokens=a.max_tokens, system=system,
            messages=[{"role": "user", "content": S.build_user_prompt(r)}],
            output_config={"effort": a.effort, "format": fmt}))
            for r in ch]
        b = client.messages.batches.create(requests=reqs)
        state.append({"batch_id": b.id, "tag": a.tag, "model": a.model, "n": len(reqs), "fetched": False})
        json.dump(state, open(state_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[s5] 배치 제출 {b.id} ({len(reqs)}건)")
    if a.wait:
        cmd_fetch(a, out, cb, rows, wait=True)
    else:
        print("[s5] 결과는 나중에: s5_label.py fetch --category ... (보통 1시간 안, 최대 24시간)")


def cmd_fetch(a, out, cb, rows, wait=False):
    import anthropic
    client = anthropic.Anthropic()
    state_path = os.path.join(out, "anthropic_batches.json")
    state = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else []
    while True:
        open_batches = [s for s in state if not s["fetched"]]
        for s in open_batches:
            b = client.messages.batches.retrieve(s["batch_id"])
            if b.processing_status != "ended":
                print(f"[s5] {s['batch_id']} 진행 중 (처리 중 {b.request_counts.processing}건)")
                continue
            recs = []
            for res in client.messages.batches.results(s["batch_id"]):
                rid, rt = res.custom_id, res.result.type
                if rt != "succeeded":
                    recs.append({"dialog_id": rid, "backend": s["tag"], "model": s["model"], "label": None,
                                 "errors": [f"batch {rt}"]})
                    continue
                msg = res.result.message
                if msg.stop_reason in ("refusal", "max_tokens"):
                    recs.append({"dialog_id": rid, "backend": s["tag"], "model": s["model"], "label": None,
                                 "errors": [f"stop_reason={msg.stop_reason}"]})
                    continue
                text = next((blk.text for blk in msg.content if blk.type == "text"), "")
                recs.append(record(rid, s["tag"], s["model"], text, cb))
            C.write_jsonl(labels_path(out, s["tag"]), recs, mode="a")
            s["fetched"] = True
            json.dump(state, open(state_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"[s5] {s['batch_id']} 결과 {len(recs)}건 저장 (실패 {sum(r['label'] is None for r in recs)})")
        if not wait or all(s["fetched"] for s in state):
            break
        time.sleep(60)


# ---------------- 로컬 LLM (vLLM, 코랩 T4) ----------------
def cmd_vllm(a, out, cb, rows):
    from vllm import LLM, SamplingParams

    schema = S.build_schema(cb)
    try:  # vLLM 0.10.2+
        from vllm.sampling_params import StructuredOutputsParams
        sp = SamplingParams(temperature=0, max_tokens=a.max_tokens, structured_outputs=StructuredOutputsParams(json=schema))
    except ImportError:  # 이전 버전
        from vllm.sampling_params import GuidedDecodingParams
        sp = SamplingParams(temperature=0, max_tokens=a.max_tokens, guided_decoding=GuidedDecodingParams(json=schema))
    # T4는 bfloat16을 지원하지 않으므로 half(float16)
    llm = LLM(model=a.model, dtype="half", max_model_len=a.max_model_len, gpu_memory_utilization=0.90, seed=0)
    system = S.build_system_prompt(cb)
    path = labels_path(out, a.tag)
    rows = pending(rows, path)
    print(f"[s5] vllm {a.model} 대상 {len(rows)}건")
    for ch in chunks(rows, 128):
        convs = [[{"role": "system", "content": system}, {"role": "user", "content": S.build_user_prompt(r)}] for r in ch]
        outs = llm.chat(convs, sp, use_tqdm=True)
        C.write_jsonl(path, [record(r["dialog_id"], a.tag, a.model, o.outputs[0].text, cb) for r, o in zip(ch, outs)], mode="a")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "collect", "estimate", "anthropic", "fetch", "vllm"])
    ap.add_argument("--category", required=True)
    ap.add_argument("--data-dir", default=C.DEFAULT_DATA_DIR)
    ap.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    ap.add_argument("--subset", default="all", choices=["all", "unique", "gold"], help="unique: 거의 중복 대화 중 대표만")
    ap.add_argument("--grep", default="", help="정규화 의도·첫 고객발화에 대한 정규식 필터 (예: '분실')")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="", help="결과 파일 이름 labels_<tag>.jsonl (기본: 백엔드별)")
    ap.add_argument("--chunk", type=int, default=15, help="prepare: 묶음당 대화 수")
    ap.add_argument("--with-reason", action="store_true", help="prepare: 검토 화면(s5b_review.py)용 판단 이유도 함께 쓰게 한다")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=5000)
    ap.add_argument("--assume-out", type=int, default=800)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    C.setup_stdout()

    api = a.cmd in ("estimate", "anthropic", "fetch")
    a.model = a.model or ("claude-opus-5-5" if api else "Qwen/Qwen2.5-7B-Instruct-AWQ")
    a.max_tokens = a.max_tokens or (8000 if api else 1500)
    if not a.tag:
        a.tag = ("claude-code" if a.cmd in ("prepare", "collect")
                 else f"api-{a.model}" if api else "vllm-" + a.model.split("/")[-1])

    out = C.out_dir_for(C.resolve_json(a.category, a.data_dir), a.out_root)
    cb = C.load_codebook(out)
    rows = [] if a.cmd in ("collect", "fetch") else select_rows(a, out)
    {"prepare": cmd_prepare, "collect": cmd_collect, "estimate": cmd_estimate,
     "anthropic": cmd_anthropic, "fetch": cmd_fetch, "vllm": cmd_vllm}[a.cmd](a, out, cb, rows)


if __name__ == "__main__":
    main()
