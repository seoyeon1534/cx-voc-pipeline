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
# 기관명 바로 뒤에 확인 어미가 붙는 경우만 잡는다. "보험료는 얼마인가요?" 같은 질문을 지우지 않도록
# 기관명과 어미 사이에 다른 말이 끼면 노이즈로 보지 않는다.
_ORG = r"(콜센터|고객센터|상담센터|은행|보험사?|카드사?|증권사?|생명|화재|손해보험|캐피탈|새마을금고|금고|농협|신협|우체국)"
_CHECK_END = r"(이지요|이죠|죠|지요|인가요|맞나요|맞죠|맞지요|입니까|맞습니까|맞나|맞아요|맞으시죠)"
GREETING_RE = re.compile(r"^(안녕하세요[.?!~ ]*)?((OO|ㅇㅇ|00)\S*\s*)?" + _ORG + r"\S{0,4}\s*" + _CHECK_END + r"\?*$")
FILLER_RE = re.compile(
    r"^(네+|예+|아+|음+|넵|그렇군요|알겠습니다|잘 ?알겠습니다|감사합니다|고맙습니다|수고하세요|수고하셨습니다|"
    r"네[,. ]*(감사합니다|알겠습니다|맞아요|맞습니다)|안녕히 ?계세요|더 ?궁금하신.*|상담을 ?종료.*|"
    r"잠시만 ?기다려 ?주세요|확인 ?감사합니다)[.!?~ ]*$"
)

# 앞말 문장 자르기 (2026-11-05 보완, 검토: 02.분석/_검토/노이즈규칙_검토_1105.md)
# 고객 발화 앞에 인사·잡담 문장이 붙고 뒤에 실제 질문이 오는 경우, 앞쪽의 앞말 문장만 잘라 낸다.
# 중간·뒤 문장은 건드리지 않는다. 다 잘려 남는 것이 없으면 그 발화를 노이즈로 본다.
_MASK = r"(?:O{2,}|0{3,}|ㅇ{2,}|X{2,})"
_END = r"[.?!~…]*$"
PREAMBLE_RULES = {
    "P1 인사·노고·맞장구": re.compile(r"^(?:네+[,. ]*|예+[,. ]*)?(?:고생(?:이)? ?(?:많으시네요|많으십니다|많으세요|하십니다|하시네요)|애 ?(?:많이 )?쓰(?:십니다|시네요)|"
                             r"수고(?:가)? ?(?:많으시네요|많으십니다|하십니다|하세요)|안녕하(?:세요|십니까)|여보세요|반갑습니다|"
                             r"알겠습니다|알겠어요|그렇군요|그렇습니까|다행이네요|다행입니다|감사합니다|고맙습니다|맞아요|맞습니다|그래요)" + _END),
    # 시점어(어제·아까·왜 등)와 함께 '전화 연결이 안 됐다'고 하거나 용건이 아니라는 말. 시점어가 없으면 실제 용건일 수 있어 자르지 않는다
    "P2 통화 연결 잡담": re.compile(r"(?:(?:어제|엊그제|그제|아까|전에|왜)\S*.{0,12}(?:전화|통화)(?: ?연결)?\S* ?(?:이|을|를)? ?(?:안 ?됐|안 ?되|안됬|못 ?했|할 수 없|끊|해외로)|"
                               r"여튼 (?:이게|그게)|(?:이게|그게) 문제가 아니|이걸 물으려고 한 ?게 아니|다른 (?:질문|문의)(?: ?사항)?(?:이|가)? ?있(?:어서|었다는)|"
                               r"깜박|잊어먹었|까먹을 뻔|핵심은 다른 문의|내 심장이야|^씁|^참내|^아 생각났다|^내가 틀리면|다시 전화했어요|"
                               r"^(?:통화|전화)(?:가|이)? ?안 ?되?(?:서|어서) (?:문의|연락|질문)드)"),
    "P4 은행 맞는지 확인": re.compile(r"맞게 (?:전화|연락|걸)|전화(?:를)? ?(?:건|걸은|걸|한) ?(?:것이|게|거)? ?맞|(?:은행|보험\S*) 번호(?:죠|가 맞)|"
                               r"(?:은행|보험|카드|증권)\S* 맞(?:죠|습니까|나요)\??$|안심 ?(?:했|이 )|마지막 통화 기회|"
                               r"전화 이용을 잘 안|양해 부탁|(?:아까|이전|전에|이 번호로).{0,25}(?:해외로|다른 (?:은행|곳)으로|이상한 곳)"),
    "P5 빈 서두": re.compile(r"^(?:\S{1,8} ?관련(?:해서|하여)? ?)?(?:궁금한 (?:내용|점|게|것|사항)이? ?있어서요|문의(?:를)? ?(?:좀 )?드리(?:려고요|려구요|고 싶어요|려고 하는데요|려고 합니다)|"
                         r"문의(?:가|할 게)? ?있어서(?:요| 전화했는데요| 전화했어요)|질문(?:을)? ?(?:좀 )?(?:드려도|해도) (?:될까요|되나요|되죠)|여쭤(?:볼|보고) (?:게|것이|싶은 게) 있어서요|"
                         r"문의 좀 할게요|문의드립니다)" + _END),
}
_CONTENT = re.compile(r"보험|카드|대출|통장|계좌|이체|송금|인증|청구|해지|가입|잔액|잔고|증명|출금|입금|펀드|연금|적금|예금|분실")
_ID_WORDS = re.compile(r"O{2,}|0{2,}|ㅇ{2,}|X{2,}|\d+|저는|제 ?이름은|이름은|성함은|생년월일은?|주민번호는?|전화번호는?|휴대폰 ?번호는?|입니다|이에요|예요|이고요|이구요|이고|"
                       r"이라고 합니다|라고 합니다|년생|년|월|일|생|번|에서 연락드렸습니다|연락드렸습니다|의|요|네|예|[\s,.?!~\-/()]")
_SENT_SPLIT = re.compile(r"(?<=[.?!])\s+")


def is_identity(sent):
    """P3 신원 답변: 이름·생년월일·전화번호 가림표를 빼면 내용이 거의 없는 문장 ('OOO입니다', 'OOO여행사에서 연락드렸습니다')"""
    return bool(re.search(_MASK, sent)) and len(_ID_WORDS.sub("", sent)) <= 4


def preamble_rule(sent):
    sent = sent.strip()
    if is_identity(sent):
        return "P3 신원 답변"
    k = next((k for k, r in PREAMBLE_RULES.items() if r.search(sent)), None)
    if k == "P2 통화 연결 잡담" and _CONTENT.search(sent):   # 내용어가 든 문장은 실제 용건일 수 있다
        return None
    return k


def strip_preamble(text):
    """앞에서부터 앞말 문장을 잘라 낸다. 반환: (남은 문장, [(규칙, 잘린 문장)])"""
    sents = [s for s in _SENT_SPLIT.split(text.strip()) if s]
    cut = []
    while sents and (k := preamble_rule(sents[0])):
        cut.append((k, sents.pop(0)))
    return " ".join(sents), cut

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


CALL_CHECK_RE = re.compile(r"^((여보세요|안녕하세요|반갑습니다|수고하십니다|네)[,.?!~ ]*)*(거기\s*)?\S{0,10}" + _ORG
                           + r"(\s*\S{0,6}(지점|센터))?\s*" + _CHECK_END + r"\s*[?.!~]*$")
COURTESY_RE = re.compile(r"^(네[,. ]*)?(수고(가)? ?(많으십니다|하십니다|하세요)|안녕하세요|여보세요|반갑습니다)[.!?~ ]*$")


def is_noise(text):
    t = text.strip()
    if not t:
        return True
    if GREETING_RE.match(t) or FILLER_RE.match(t) or COURTESY_RE.match(t):
        return True
    # "안녕하세요? OO은행 맞습니까?" 같은 짧은 연결 확인 멘트
    return len(t) <= 30 and bool(CALL_CHECK_RE.match(t))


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
