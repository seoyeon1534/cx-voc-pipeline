"""라벨 스키마·프롬프트·검증 (방안 A 분류 + 방안 B 추출을 대화 1건 → JSON 1개로).

Claude Code, Anthropic API, 로컬 LLM(vLLM) 세 가지 방식이 모두 이 모듈의
build_schema / build_system_prompt / build_user_prompt / validate 를 쓴다.
"""
import json

import common as C


def codes(codebook, axis):
    return [v["code"] for v in codebook[axis]]


def case_values(codebook):
    cases = [c for c in codebook.get("사건_목록", []) if c]
    return cases + ["기타"] if cases else []


def build_schema(codebook):
    """JSON Schema. 구조화 출력(Anthropic output_config, vLLM guided decoding)에 그대로 넣는다."""
    cases = case_values(codebook)
    ints = {"type": "array", "items": {"type": "integer"}}
    strs = {"type": "array", "items": {"type": "string"}}
    obj = lambda props: {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    return obj({
        "사건": {"type": "string", "enum": cases} if cases else {"type": "string"},
        "해결경로": {"type": "string", "enum": codes(codebook, "해결경로")},
        "UI문제유형": {"type": "string", "enum": codes(codebook, "UI문제유형")},
        "근거_문장": ints,
        "긴급조치": strs,
        "채널": {"type": "array", "items": {"type": "string", "enum": codebook["채널"]}},
        "처리_절차": strs,
        "조건별_서류": {"type": "array", "items": obj({
            "조건": {"type": "string", "enum": codebook["조건"]},
            "서류": strs,
            "근거_문장": ints,
        })},
        "고객_후속질문": strs,
    })


def build_system_prompt(codebook):
    """모든 요청에 공통인 부분. 바이트가 바뀌면 프롬프트 캐시가 깨지므로 정렬·고정된 형태로 만든다."""
    lines = [
        "당신은 금융·보험 콜센터 상담 대화를 분석하는 라벨러입니다.",
        "대화 1건을 읽고, 아래 코드북에 따라 JSON 하나를 출력합니다.",
        "목적은 두 가지입니다. (A) 고객이 왜 앱에서 해결하지 못하고 전화했는지 파악한다. "
        "(B) 사건별로 '지금 할 일, 상황별 필요 서류, 처리 방법, 자주 묻는 질문'을 한 페이지로 정리한다.",
        "",
        "## 입력 형식",
        "각 줄은 '[문장번호] 화자: 발화' 입니다. 근거_문장에는 이 문장번호(정수)를 씁니다.",
        "",
        "## 필드 규칙",
    ]
    cases = case_values(codebook)
    if cases:
        lines.append(f"- 사건: 다음 중 하나. 맞는 것이 없으면 '기타'. {json.dumps(cases, ensure_ascii=False)}")
        lines += [f"  - {r}" for r in codebook.get("사건_규칙", [])]
    else:
        lines.append("- 사건: 고객이 겪은 일을 2~8글자 명사구로 (예: '통장 분실', '실손보험 청구', '착오송금').")
    lines.append("- 해결경로: 상담사가 안내한 해결 방법 기준으로 하나를 고릅니다.")
    for v in codebook["해결경로"]:
        extra = "".join(f" {k}: {v[k]}" for k in ("포함", "제외") if v.get(k))
        lines.append(f"  - {v['code']}: {v['정의']}{extra}")
    lines.append("- UI문제유형: 고객이 전화하게 된 원인을 앱 사용 관점에서 하나 고릅니다.")
    for v in codebook["UI문제유형"]:
        extra = "".join(f" {k}: {v[k]}" for k in ("포함", "제외") if v.get(k))
        lines.append(f"  - {v['code']}: {v['정의']}{extra}")
    lines += [
        "- 근거_문장: 해결경로와 UI문제유형을 판단한 핵심 문장번호 1~4개.",
        "- 긴급조치: 상담사가 '먼저' 하라고 한 일 (예: 분실신고, 지급정지, 경찰 신고). 없으면 빈 배열.",
        f"- 채널: 처리 방법으로 안내된 채널. 허용값 {json.dumps(codebook['채널'], ensure_ascii=False)}",
        "- 처리_절차: 상담사가 안내한 처리 순서를 짧은 명령문 단계로 (예: '영업점 방문', '청구서 작성', '서류 팩스 전송'). 최대 6개.",
        f"- 조건별_서류: 상담사가 말한 필요 서류를 조건별로 묶습니다. 조건 허용값 {json.dumps(codebook['조건'], ensure_ascii=False)}. "
        "누구에게나 필요하면 '공통'. 서류명은 짧은 표준 명칭으로 씁니다 (예: '위임서류' → '위임장', '도장' → '거래인감').",
        "- 고객_후속질문: 첫 문의 이후 고객이 덧붙여 물은 질문을 짧은 의문문으로 다듬어 씁니다 (예: '본인이 꼭 방문해야 하나요?'). 최대 5개.",
        "",
        "## 원칙",
        "- 대화에 나온 내용만 씁니다. 일반 상식으로 서류나 절차를 보태지 않습니다.",
        "- 상담사가 질문과 맞지 않는 답을 했으면 그 답에서 서류를 뽑지 않습니다.",
        "- 개인정보(이름, 주소, 번호)는 옮겨 적지 않습니다.",
        "- JSON 외의 텍스트는 출력하지 않습니다.",
    ]
    return "\n".join(lines)


# 골드표본 검토 화면(s5b_review.py)에 보여 줄 판단 이유. 라벨 스키마와 분리해서 집계에는 쓰지 않는다.
REASON_GUIDE = "\n".join([
    "label 과 함께 reason 객체를 씁니다. 사람 라벨러가 대조할 때 읽는 설명이므로 짧은 한국어 문장으로, 문장번호를 [n] 형식으로 인용합니다.",
    '형식: {"사건": "...", "해결경로": "...", "UI문제유형": "...", "서류": "...", "용어_메모": ["...", ...], "데이터_주의": ["...", ...]}',
    "- 사건/해결경로/UI문제유형: 왜 그 값을 골랐는지, 헷갈린 다른 값이 있으면 왜 아닌지 (예: '[8] 앱 메뉴 경로 안내, 고객이 시도한 흔적 없음 → 못찾음 아님').",
    "- 서류: 서류로 본 것과 서류에서 뺀 것(인증 수단 등)의 이유. 서류가 없으면 '서류 언급 없음'.",
    "- 용어_메모: 상품명·특약명·업계 용어·오타를 문맥으로 어떻게 해석했는지 (예: '재해상해특약: [8] 재해장해급여금, [10] 2~6급 차등 → 재해 장해 등급별 정액 지급'). 없으면 빈 배열.",
    "- 데이터_주의: 화자 오표기, 발화 순서 어긋남, 동문서답, 익명화 누락 등 원문 품질 문제. 없으면 빈 배열.",
])


def build_user_prompt(row):
    return f"대화ID: {row['dialog_id']}\n카테고리: {row.get('category', '')}\n\n{row['transcript']}"


def _str_list(x, limit=None):
    out = [s.strip() for s in (x or []) if isinstance(s, str) and s.strip()]
    return out[:limit] if limit else out


def _int_list(x):
    out = []
    for v in x or []:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            pass
    return out


def validate(obj, codebook):
    """LLM 출력 dict를 정리한다. (정리된 dict, 오류 목록). 허용값 밖의 값은 '기타'/'판단불가' 등으로 바꾸고 오류로 기록."""
    errs = []
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError as e:
            return None, [f"JSON 파싱 실패: {e}"]
    if not isinstance(obj, dict):
        return None, ["JSON 객체가 아님"]

    def pick(field, allowed, fallback):
        v = obj.get(field, "")
        if v in allowed:
            return v
        errs.append(f"{field} 허용값 아님: {v!r}")
        return fallback

    cases = case_values(codebook)
    case = str(obj.get("사건", "")).strip()
    if cases and case not in cases:
        errs.append(f"사건 허용값 아님: {case!r}")
        case = "기타"
    conds = codebook["조건"]
    docs = []
    for d in obj.get("조건별_서류") or []:
        if not isinstance(d, dict):
            continue
        cond = d.get("조건") if d.get("조건") in conds else "기타"
        docs.append({"조건": cond, "서류": _str_list(d.get("서류")), "근거_문장": _int_list(d.get("근거_문장"))})
    clean = {
        "사건": case,
        "해결경로": pick("해결경로", codes(codebook, "해결경로"), "판단불가"),
        "UI문제유형": pick("UI문제유형", codes(codebook, "UI문제유형"), "해당없음"),
        "근거_문장": _int_list(obj.get("근거_문장")),
        "긴급조치": _str_list(obj.get("긴급조치")),
        "채널": [c for c in _str_list(obj.get("채널")) if c in codebook["채널"]],
        "처리_절차": _str_list(obj.get("처리_절차"), 6),
        "조건별_서류": [d for d in docs if d["서류"]],
        "고객_후속질문": _str_list(obj.get("고객_후속질문"), 5),
    }
    return clean, errs


def read_labels(path):
    """labels_*.jsonl -> {dialog_id: label}. 실패 행(label 없음)은 건너뛴다."""
    return {r["dialog_id"]: r["label"] for r in C.read_jsonl(path) if r.get("label")}
