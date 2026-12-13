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
- 토픽 모델 매개변수(임베딩·UMAP·HDBSCAN·단어)는 코드에 쓰지 않고 `02.분석\_params\topic_params.json`(처음엔 `references/topic_params_default.json` 복사)에서 읽는다. 3단계·4t·민감도 실험이 모두 `scripts/topic_params.py`를 거친다. 실행마다 `*_manifest.json`(매개변수 전체·라이브러리 버전·결과 요약)을 남긴다. UMAP 결과는 설정 해시별로 캐시해서 같은 설정이면 토픽 번호가 바뀌지 않는다.

## 단계

| 단계 | 명령 | 산출물 | 누가 |
|---|---|---|---|
| 1 대화 테이블 | `s1_build.py --category X` | dialogs.csv, utterances.csv, s1_summary.md | 스크립트 |
| 2 TF-IDF | `s2_explore.py --category X` | tokens.csv, tfidf_*.csv, s2_summary.md | 스크립트 |
| 3 임베딩·중복·BERTopic | `s3_topics.py --category X` | dialog_topics.csv, topic_info.csv, s3_summary.md | 스크립트 (CPU 약 6분, GPU 자동 사용) |
| 4a 코드북 | `s4_codebook_gold.py init --category X` | codebook.json, case_candidates.md | 스크립트 → **Claude가 사건_목록 작성** |
| 4t 사건 트리·소주제 후보 | `s4t_subtopics.py pool` → `s4t_subtopics.py candidates` (4개 카테고리 모두 3단계·4a가 끝난 뒤, `--category` 없음) | `02.분석\_사건트리\`: tree.json(사람이 고침), s4t_pool_summary.md, pooled_*.csv, subtopic_candidates.md/csv, topic_case_links.csv | 스크립트 → **Claude가 subtopic_draft.md 작성** → 사람 검토. 아래 "4t" 참고 |
| 4b 골드표본 | `s4_codebook_gold.py gold --category X` (기본 50건, `gold_example_ids.txt` 대화 제외. 층: 토픽 소속 / -1 가까움·경계 / -1 멂(최소 `--far-min` 5건), 순서 무작위) | gold_A.csv, gold_B.csv, gold_guide.md, gold_strata.csv(층·가중치, 라벨링 끝날 때까지 비공개) | 스크립트 → **사람 2명이 라벨** (사건적합도 칸 포함). 코드북을 고친 뒤에는 `gold`가 아니라 `guide` 명령으로 가이드만 다시 쓴다 |
| 5 LLM 라벨링 | `s5_label.py <백엔드> --category X` | labels_<tag>.jsonl | 아래 "라벨링 백엔드" |
| 5b 골드 검토 화면 | `s5b_review.py --category X [--tag gold-claude]` | gold_review.html | 사람이 블라인드 라벨 → Claude 대조 → CSV 내보내기 |
| 6 품질 검증 | `s6_agree.py --category X [--labels ...]` 또는 `s6_agree.py --pool A B C D [--tag ...]` | agree_report.md (합산: 02.분석\agree_report_pooled.md). 카파·서류 F1·사건 목록 커버리지(적합도, 층 가중) | 스크립트 |
| 7 결과 | `s7_report.py --category X [--labels ...]` | planA_report.md, planA_*.csv, planB_cases.json, onestop.html | 스크립트 |
| 검토 민감도·신뢰도 | `sx_sensitivity.py run --scope 잔고` 또는 `--scope pooled` (`--factors ...`로 일부만) | `02.분석\_검토\민감도\<범위>\`: runs.csv, seed_floor.json, report.md | 스크립트 → 최종 보고서 전에 검토. 아래 "검토 단계" |

각 단계가 끝나면 해당 `*_summary.md` / 리포트를 읽고 사용자에게 핵심만 보고한다.

### 4a. 사건 목록 작성 (Claude가 판단하는 단계)

`case_candidates.md`(토픽별 상위 단어·의도·예시, 의도 상위 60)를 읽고 `codebook.json` 의 `사건_목록`을 20~40개로 채운다.

- 사용자 관점의 사건명으로 쓴다: "통장 분실", "실손보험 청구", "착오송금". 상담 분류명("사고보상문의")은 쓰지 않는다.
- 조건(본인/법인 등)에 따라 서류가 크게 다르면 사건을 나눈다 (예: 개인 통장 분실 / 법인 통장 분실).
- 사건마다 근거로 삼은 토픽 번호를 `codebook.json`의 `사건_근거토픽` ({사건: [토픽 번호]})에 함께 기록한다. 4t단계가 이것으로 통합 토픽과 사건을 연결한다.
- 사용자에게 목록을 보여주고 확인받은 뒤 라벨링으로 넘어간다. 라벨링 후에 목록을 바꾸면 다시 라벨링해야 한다.

### 4t. 사건 트리·소주제 후보 (4개 카테고리를 합쳐서)

나무는 대주제(상품군) → 중주제(업무) → 소주제(상황, 원스톱 페이지 1장)다. 대·중주제는 `tree.json`(처음엔 `references/tree_default.json` 복사)에 사람이 정하고, 소주제는 데이터에서 찾는다.

1. `pool`: 카테고리별 3단계 임베딩을 합쳐 BERTopic을 다시 돌린다 (통합 토픽). 대화마다 대주제·중주제 키워드 태그를 붙이고, 토픽별 파일 순도와 대주제 순도를 낸다. 대주제 순도가 파일 순도보다 높으면 나무 구조가 데이터와 맞는다는 근거다.
2. `review`: 카테고리 토픽마다 연결된 사건과 원문 예시 6건을 나란히 적은 검토 시트(`case_topic_review.md/.csv`)를 만든다. Claude가 **모든 토픽의 원문을 읽고** 근거 토픽을 판정·수정한 뒤 `candidates`로 넘어간다. 상위 단어만 보고 근거 토픽을 정하면 틀린다 (예: "안 되는" = 청구 거절).
3. `candidates`: 통합 토픽을 기존 사건과 연결한다. 연결 근거는 ① 근거토픽 ② 골드 라벨 ③ 사건명 유사도 순으로 쓴다. 기존 사건·새 후보마다 플래그(여러파일, 같은토픽사건, 질문형이름, 토픽근거없음 등)를 붙인 후보표를 만든다.
4. Claude가 `subtopic_candidates.md`를 읽고 `subtopic_draft.md`를 쓴다. 합치기·이름 바꾸기·새 소주제·부모 대주제를 정하고, 소주제마다 근거(기존 사건명, "통합토픽 N(대화 수)", 예시 발화 1개)를 적는다. 통합토픽 번호와 소주제 번호(#)를 섞어 쓰지 않는다. 연결이 없는 새 후보 토픽은 원문을 읽고 정한다. 조건(본인·대리인·법인·미성년자)으로는 소주제를 나누지 않는다 (상속은 예외: 상황 자체).
5. 사용자 검토 후 코드북 v4(소주제 + 부모)를 만든다. 단계 설명과 검증 방법은 `_사건트리/README_단계설명.md`에 있다.

메모리가 부족하면(16,000건) 실패할 수 있어서 `pool`은 UMAP을 BERTopic(torch)보다 먼저 돌린다. 긴 실행은 로그 파일로 백그라운드에서 돌린다.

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

**권장 순서:** 카테고리당 골드표본 50건 → Claude 1차 라벨(`prepare --subset gold --tag gold-claude --with-reason --chunk 13` → 서브에이전트 → `collect --tag gold-claude`) → `s5b_review.py` 로 검토 화면 생성 → 사람 2명이 각자 블라인드 라벨 후 Claude와 대조, `gold_A.csv`/`gold_B.csv` 로 내보내기 → `s6_agree.py --category X` (사건 축, 사람–사람) → 4개 카테고리가 모이면 `s6_agree.py --pool ... --tag gold-claude` (해결경로·UI문제유형·서류, 약 200건) → 카파 ≥ 0.7, 서류 F1 확인 → 통과한 백엔드로 `--subset unique` 전체 실행. 거의 중복(첫 두 고객발화 코사인 ≥ 0.95)은 대표 1건만 라벨해도 비율 분석에 충분하다.

**`--with-reason`:** 서브에이전트가 label 과 함께 `reason`(축별 판단 이유, 용어 메모, 데이터 주의)을 쓴다. 검토 화면에만 쓰고 집계에는 쓰지 않는다. 형식은 `schema.REASON_GUIDE`.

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

## 검토 단계 (최종 보고서 전)

방법별 검토표와 신뢰도 실험 설명은 `02.분석\_검토\README_검토단계.md`에 있다 (단계별 기법·설정·이유·검토 질문, BERTopic ①~⑧ 단계별 매개변수).

- **seed 바닥:** 기준 설정을 seed만 바꿔 여러 번 돌린 실행끼리의 쌍별 ARI. 우연에 의한 변동 폭이다.
- **OFAT:** `topic_params.json`의 `실험.변인`을 하나씩 바꾸고 나머지는 기준값. 기준 실행 대비 ARI가 seed 바닥(평균 − 2×표준편차) 안이면 "둔감", 밖이면 "민감"으로 판정한다. 단어 변인(min_df 등)은 토픽 배정을 바꾸지 않으므로 NPMI·diversity만 본다.
- 실험은 UMAP→HDBSCAN을 직접 돌린다 (BERTopic의 토픽 배정과 같음). 대표 단어는 같은 c-TF-IDF 식으로 계산한다. 본 산출물은 건드리지 않는다.
- 결과를 보고할 때는 seed 바닥, 변인별 판정표, 실행 기록(`*_manifest.json`)의 라이브러리 버전을 함께 적는다.
