"""공통 유틸: 데이터 로드, 경로, 발화 정제 규칙.

콘솔(cp949)에서 한글 출력이 깨지므로, 모든 스크립트는 결과를 UTF-8 파일로 쓰고
stdout에는 짧은 진행 상황만 출력한다.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 코랩 등 다른 환경에서는 환경변수 VOC_DATA_DIR / VOC_OUT_ROOT 로 바꾼다
DEFAULT_DATA_DIR = os.environ.get(
    "VOC_DATA_DIR",
    r"f:\022.민원(콜센터) 질의-응답 데이터\01.데이터\1.Training\금융보험\민원(콜센터) 질의응답_금융보험_사고 및 보상 문의_Training")
DEFAULT_OUT_ROOT = os.environ.get("VOC_OUT_ROOT", r"f:\022.민원(콜센터) 질의-응답 데이터\02.분석")

TEXT_FIELDS = ["고객질문(요청)", "상담사질문(요청)", "고객답변", "상담사답변"]

# 인사말·맞장구·종료 멘트: 첫 실질 발화 선택과 고객 텍스트 구성에서 제외
GREETING_RE = re.compile(
    r"^(안녕하세요[.?!~ ]*)?((OO|ㅇㅇ|00)\S*\s*)?(콜센터|고객센터|은행|보험|카드|증권)?\S*(이지요|이죠|인가요|맞나요|맞죠)\?*$"
)
FILLER_RE = re.compile(
    r"^(네+|예+|아+|음+|넵|그렇군요|알겠습니다|잘 ?알겠습니다|감사합니다|고맙습니다|수고하세요|수고하셨습니다|"
    r"네[,. ]*(감사합니다|알겠습니다|맞아요|맞습니다)|안녕히 ?계세요|더 ?궁금하신.*|상담을 ?종료.*|"
    r"잠시만 ?기다려 ?주세요|확인 ?감사합니다)[.!?~ ]*$"
)

# 상담사 안내 신호 (키워드 기반 1차 신호, 최종 판단은 LLM 라벨)
SIGNALS = {
    "sig_digital": r"앱|어플|홈페이지|인터넷뱅킹|모바일|메뉴|화면|스마트폰뱅킹|온라인",
    "sig_offline": r"영업점|지점|방문|창구|팩스|우편|등기",
    "sig_document": r"서류|신분증|진단서|영수증|등본|증명서|확인서|소견서|청구서|인감|위임장|사본|처방전",
    "sig_error": r"오류|에러|장애|안 ?돼|안 ?되|잠김|잠겼|정지|실패",
    "sig_auth": r"비밀번호|인증서|OTP|보안카드|본인인증|로그인|공인인증|공동인증",
}


def setup_stdout():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def category_of(json_path):
    """'..._금융보험_사고 및 보상 문의_Training.json' -> '사고 및 보상 문의'"""
    name = os.path.splitext(os.path.basename(json_path))[0]
    m = re.search(r"금융보험_(.+?)_(Training|Validation)$", name)
    return m.group(1) if m else name


def find_json_files(data_dir=DEFAULT_DATA_DIR):
    return sorted(
        os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith(".json")
    )


def resolve_json(category, data_dir=DEFAULT_DATA_DIR):
    """카테고리 이름(부분 일치, 공백 무시)으로 JSON 경로를 찾는다."""
    key = re.sub(r"\s+", "", category)
    hits = [p for p in find_json_files(data_dir) if key in re.sub(r"\s+", "", category_of(p))]
    if len(hits) != 1:
        raise SystemExit(f"카테고리 '{category}'에 맞는 JSON이 {len(hits)}개입니다: {hits}")
    return hits[0]


def out_dir_for(json_path, out_root=DEFAULT_OUT_ROOT):
    d = os.path.join(out_root, category_of(json_path).replace(" ", "_"))
    os.makedirs(d, exist_ok=True)
    return d


def load_utterances(json_path):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for r in data:
        r = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
        r["문장번호"] = int(r["문장번호"])
        r["발화"] = next((r[k] for k in TEXT_FIELDS if r.get(k)), "")
        rows.append(r)
    return rows


def group_dialogs(rows):
    D = defaultdict(list)
    for r in rows:
        D[r["대화셋일련번호"]].append(r)
    for v in D.values():
        v.sort(key=lambda x: x["문장번호"])
    return dict(sorted(D.items()))


CALL_CHECK_RE = re.compile(r"(OO|ㅇㅇ|콜센터|고객센터|은행|보험|카드|증권).{0,16}(지요|죠|인가요|맞나요|맞죠|입니까|맞습니까|맞나)\s*[?.]*$")
COURTESY_RE = re.compile(r"^(네[,. ]*)?(수고(가)? ?(많으십니다|하십니다|하세요)|안녕하세요|여보세요|반갑습니다)[.!?~ ]*$")


def is_noise(text):
    t = text.strip()
    if not t:
        return True
    if GREETING_RE.match(t) or FILLER_RE.match(t) or COURTESY_RE.match(t):
        return True
    # "안녕하세요? OO은행 맞습니까?" 같은 짧은 연결 확인 멘트
    return len(t) <= 30 and bool(CALL_CHECK_RE.search(t))


def normalize_intent(s):
    s = re.sub(r"[\s/·,]+", "", s or "")
    return s.replace("및", "")


def dialog_intent(utts):
    c = Counter(normalize_intent(u["고객의도"]) for u in utts if u["화자"] == "고객" and u["고객의도"])
    raw = Counter(u["고객의도"] for u in utts if u["화자"] == "고객" and u["고객의도"])
    return (raw.most_common(1)[0][0] if raw else ""), (c.most_common(1)[0][0] if c else "")


def transcript(utts):
    """LLM·사람 라벨링용: '[3] 고객: ...' 형식"""
    return "\n".join(f'[{u["문장번호"]}] {u["화자"]}: {u["발화"]}' for u in utts)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, items, mode="w"):
    with open(path, mode, encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def load_codebook(out_dir):
    p = os.path.join(out_dir, "codebook.json")
    if not os.path.exists(p):
        raise SystemExit(f"codebook.json이 없습니다: {p}  (s4_codebook_gold.py init 을 먼저 실행하세요)")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_dialogs(out_dir):
    """1단계 dialogs.csv + (있으면) 3단계 dialog_topics.csv 를 합친 DataFrame"""
    import pandas as pd
    df = pd.read_csv(os.path.join(out_dir, "dialogs.csv"), dtype=str).fillna("")
    tp = os.path.join(out_dir, "dialog_topics.csv")
    if os.path.exists(tp):
        df = df.merge(pd.read_csv(tp, dtype=str).fillna(""), on="dialog_id", how="left")
    return df


def latest_labels(out_dir):
    """가장 최근에 수정된 labels_*.jsonl 경로"""
    cands = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.startswith("labels_") and f.endswith(".jsonl")]
    if not cands:
        raise SystemExit(f"labels_*.jsonl 이 없습니다: {out_dir}  (5단계 라벨링을 먼저 하세요)")
    return max(cands, key=os.path.getmtime)


def load_doc_synonyms():
    with open(os.path.join(SKILL_DIR, "references", "doc_synonyms.json"), encoding="utf-8") as f:
        syn = json.load(f)
    lookup = {}
    for canon, variants in syn.items():
        lookup[re.sub(r"\s+", "", canon)] = canon
        for v in variants:
            lookup[re.sub(r"\s+", "", v)] = canon
    return lookup


def normalize_doc(name, lookup):
    """서류명 정규화. 사전에 없으면 (원문, False)"""
    k = re.sub(r"[\s()\[\]]+", "", name)
    if k in lookup:
        return lookup[k], True
    # 부분 일치: 가장 긴 사전 키가 포함되면 그 표준명
    best = max((key for key in lookup if len(key) >= 3 and key in k), key=len, default=None)
    if best:
        return lookup[best], True
    return name.strip(), False
