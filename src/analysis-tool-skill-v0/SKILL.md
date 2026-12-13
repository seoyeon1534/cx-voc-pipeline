---
name: callcenter-voc
description: AI허브 '민원(콜센터) 질의-응답' 금융보험 데이터(사고 및 보상 문의 / 상품 가입 및 해지 / 이체출금대출서비스 / 잔고 및 거래내역)를 카테고리별로 분석해 방안 A(금융앱 UI 개선 후보: 사건 × 해결경로 교차표)와 방안 B(사건별 서류·절차 원스톱 페이지)를 만드는 파이프라인. kiwipiepy·TF-IDF·문장 임베딩·BERTopic·코드북·골드표본·코헨 카파·LLM 라벨링을 쓴다. "콜센터 분석", "원스톱 센터", "UI 개선 후보", "카테고리 분석 돌려줘", "/callcenter-voc" 요청 시 사용. 리뷰 데이터나 다른 도메인 데이터에는 쓰지 않는다.
---

# callcenter-voc

콜센터 대화(화자 2명, 대화 1건 = 문의 1건)를 리뷰 분석 틀에 맞춰 분석한다.
고객 발화는 "무슨 문제인가"(토픽), 상담사 발화는 "어떻게 해결됐나"(라벨)에 쓴다. 두 화자를 섞어 토픽 모델에 넣지 않는다.

배경 설명과 설계 근거는 `f:\022.민원(콜센터) 질의-응답 데이터\실현방안_정리.md` 에 있다.

## 실행 규칙

- 스크립트 위치: `~/.claude/skills/callcenter-voc/scripts/`. 그 폴더로 `cd` 한 뒤 `PYTHONUTF8=1 python <스크립트> ...` 로 실행한다.
- 모든 스크립트는 `--category` 를 받는다. 부분 일치이고 공백은 무시한다: `"사고 및 보상"`, `"상품 가입"`, `"이체출금"`, `"잔고"`.
- 결과는 `f:\022.민원(콜센터) 질의-응답 데이터\02.분석\<카테고리>\` 에 쌓인다. 경로는 `--data-dir`, `--out-root` 또는 환경변수 `VOC_DATA_DIR`, `VOC_OUT_ROOT` 로 바꾼다.
- 콘솔(cp949)에서 한글이 깨지므로 결과는 파일(`*_summary.md`, `*.csv`)을 Read로 읽어서 확인한다.
- 필요 패키지: `pandas scikit-learn kiwipiepy sentence-transformers bertopic` (+ API 라벨링 시 `anthropic`, GPU 로컬 라벨링 시 `vllm`).
- 사람이 작업하는 파일(`codebook.json`, `gold_A.csv`, `gold_B.csv`)은 스크립트가 덮어쓰지 않는다. `--force` 는 사용자가 명시적으로 원할 때만 쓴다.

## 단계

| 단계 | 명령 | 산출물 | 누가 |
|---|---|---|---|
| 1 대화 테이블 | `s1_build.py --category X` | dialogs.csv, utterances.csv, s1_summary.md | 스크립트 |
| 2 TF-IDF | `s2_explore.py --category X` | tokens.csv, tfidf_*.csv, s2_summary.md | 스크립트 |
| 3 임베딩·중복·BERTopic | `s3_topics.py --category X` | dialog_topics.csv, topic_info.csv, s3_summary.md | 스크립트 (CPU 약 6분, GPU 자동 사용) |
| 4a 코드북 | `s4_codebook_gold.py init --category X` | codebook.json, case_candidates.md | 스크립트 → **Claude가 사건_목록 작성** |
| 4b 골드표본 | `s4_codebook_gold.py gold --category X --n 200` | gold_A.csv, gold_B.csv, gold_guide.md | 스크립트 → **사람 2명이 라벨** |
| 5 LLM 라벨링 | `s5_label.py <백엔드> --category X` | labels_<tag>.jsonl | 아래 "라벨링 백엔드" |
| 6 품질 검증 | `s6_agree.py --category X [--labels ...]` | agree_report.md, agree_disagreements.csv | 스크립트 |
| 7 결과 | `s7_report.py --category X [--labels ...]` | planA_report.md, planA_*.csv, planB_cases.json, onestop.html | 스크립트 |

각 단계가 끝나면 해당 `*_summary.md` / 리포트를 읽고 사용자에게 핵심만 보고한다.

### 4a. 사건 목록 작성 (Claude가 판단하는 단계)

`case_candidates.md`(토픽별 상위 단어·의도·예시, 의도 상위 60)를 읽고 `codebook.json` 의 `사건_목록`을 20~40개로 채운다.

- 사용자 관점의 사건명으로 쓴다: "통장 분실", "실손보험 청구", "착오송금". 상담 분류명("사고보상문의")은 쓰지 않는다.
- 조건(본인/법인 등)에 따라 서류가 크게 다르면 사건을 나눈다 (예: 개인 통장 분실 / 법인 통장 분실).
- 사용자에게 목록을 보여주고 확인받은 뒤 라벨링으로 넘어간다. 라벨링 후에 목록을 바꾸면 다시 라벨링해야 한다.

### 5. 라벨링 백엔드

출력 스키마와 프롬프트는 세 백엔드가 같다 (`scripts/schema.py`, 코드북에서 생성). 공통 옵션: `--subset all|unique|gold`, `--grep 정규식`, `--limit N`. 이미 라벨된 대화는 건너뛰므로 끊겨도 같은 명령으로 이어서 한다.

| 백엔드 | 명령 | 언제 |
|---|---|---|
| **Claude Code** | `prepare --chunk 15` → 서브에이전트가 chunk 별로 라벨 → `collect` | 시범(30~50건), 골드표본 비교용. API 키 불필요 |
| **Anthropic API** | `estimate` → `anthropic [--model ...] [--wait]` → `fetch` | 전체 데이터. Batches API(50% 할인) + 구조화 출력 + 시스템 프롬프트 캐시 |
| **로컬 LLM (코랩 T4)** | `vllm --model Qwen/Qwen2.5-7B-Instruct-AWQ` | API 비용 없이 전체. 품질은 반드시 6단계로 확인 |

**Claude Code 백엔드 절차**
1. `s5_label.py prepare --category X --grep "분실" --limit 30` → `label_queue/claude-code/chunk_NNN.md`
2. chunk 마다 general-purpose 서브에이전트를 **병렬로** 띄운다. 프롬프트: chunk 파일을 전부 읽고, 대화마다 `{"dialog_id": ..., "label": {...}}` 한 줄씩 `chunk_NNN.out.jsonl` 에 쓰고, json 파싱을 확인하라. 대화에 없는 서류·절차를 보태지 말라.
3. `s5_label.py collect --category X` → `labels_claude-code.jsonl` (허용값 밖의 값은 보정하고 errors 에 기록)

**Anthropic API 백엔드**
- 모델 기본값은 `claude-opus-5-5`, effort `low`. 더 싼 모델(`--model claude-haiku-5-5` 등)은 **사용자가 고를 때만** 바꾼다. 실행 전 `estimate` 결과를 보여주고 비용 승인을 받는다.
- 키 확인: `ANTHROPIC_API_KEY` 가 없으면 `ant auth status` 로 확인하고, 없으면 사용자에게 `ant auth login` 또는 키 설정을 안내한다.
- 배치 상태는 `anthropic_batches.json` 에 저장된다. 나중에 `fetch` 로 받는다.

**권장 순서:** 골드표본 200건을 사람이 라벨 → 같은 200건을 LLM 백엔드로 라벨(`--subset gold`) → `s6_agree.py` 에서 사람–LLM 카파 ≥ 0.7, 서류 F1 확인 → 통과한 백엔드로 `--subset unique` 전체 실행. 거의 중복(첫 두 고객발화 코사인 ≥ 0.95)은 대표 1건만 라벨해도 비율 분석에 충분하다.

### 6. 품질 검증 해석

- 카파 0.7 이상: 충분. 0.4~0.7: `agree_disagreements.csv` 의 반복 불일치를 보고 codebook.json 정의·포함·제외 기준을 고친다. 0.4 미만: 축 자체를 다시 설계한다.
- 서류 추출은 분류가 아니라서 정밀도(엉뚱한 서류)와 재현율(빠뜨린 서류)로 본다.
- 사람 A·B 사이 카파가 먼저 0.7을 넘어야 LLM 비교가 의미 있다.

### 7. 결과 읽기

- `planA_report.md`: 탐색개선 비중(앱에 있는데 전화) / 오프라인 비중(디지털 전환 후보)이 큰 사건이 UI 개선 후보다. 건수는 구축 데이터라 실제 콜 비율이 아니므로 앱 리뷰 분석과 교차 확인하라고 함께 보고한다.
- `onestop.html`: 사건별 6개 블록(지금 할 일 / 상황 고르기 / 서류 체크리스트 / 처리 방법 / FAQ / 저장). 오프라인 비중 × 대화 수 순으로 정렬된다. '검증 필요' 표시(언급 2건 미만 또는 조건 내 20% 미만)와 '사전 미등록 서류'는 공식 안내로 확인할 대상이다.
- 사전에 없는 서류명이 자주 보이면 `references/doc_synonyms.json` 에 추가하고 6·7단계를 다시 돌린다.

## 코랩 T4 GPU

`colab/callcenter_voc_t4.ipynb` 를 쓴다. GPU가 이득인 곳은 두 군데뿐이다.

- 3단계 임베딩: CPU 카테고리당 약 6분 → T4 1분 미만. 4개 카테고리 전체를 돌리거나 `BAAI/bge-m3` 같은 큰 모델을 시험할 때 쓴다.
- 5단계 로컬 LLM 라벨링: vLLM + Qwen2.5-7B-Instruct-AWQ(4bit, float16). API 비용은 없지만 7B 모델은 한국어 판단 품질이 Claude보다 낮을 수 있어, 골드표본 카파로 먼저 검증한다.

1·2·4·6·7단계는 PC에서 하는 편이 빠르다. 드라이브 `MyDrive/callcenter-voc/` 에 `scripts/`, `references/`, `data/`(JSON 4개), `02.분석/`(codebook.json 포함)을 올리고 노트북의 `VOC_DATA_DIR`, `VOC_OUT_ROOT` 를 맞춘다. 결과 `labels_vllm-*.jsonl` 을 PC의 같은 폴더로 가져와 6·7단계를 돌린다.

## 데이터 주의점

- 대화의 약 90%가 정확히 20턴인 시나리오 구축 데이터다. 턴 수를 불편 지표로 쓰지 않는다.
- `"개체명 "` 키 끝 공백, 문자열 `문장번호`, 4개 필드 중 하나에만 든 발화 — `common.load_utterances` 가 처리한다.
- 회사명이 익명화(OO)됐고 2021년 기준이다. 데이터로는 **구조**(사건·조건·고객 궁금증)를 뽑고, 서류 **내용**은 공식 자료로 확정한다.
