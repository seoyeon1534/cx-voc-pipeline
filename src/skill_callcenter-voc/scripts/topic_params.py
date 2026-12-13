"""토픽 모델 매개변수와 BERTopic 단계 구성 (3단계, 4t단계, 민감도 실험이 함께 쓴다).

BERTopic 은 아래 단계를 차례로 거친다. 단계마다 매개변수를 topic_params.json 의 한 구역에서 읽는다.
  ① 문서 텍스트 선택 [임베딩.text]  ② 문장 임베딩 [임베딩.model]  ③ 차원 축소 UMAP [UMAP.*]
  ④ 밀도 군집 HDBSCAN [HDBSCAN.*] → 토픽 번호 (-1 = 어디에도 속하지 않음)
  ⑤ 토큰화 kiwi [단어.pos/min_len/user_dict]  ⑥ 단어 빈도 CountVectorizer [단어.min_df]  ⑦ c-TF-IDF 대표 단어 [단어.top_n]
  ⑧ (선택) 토픽 합치기 [토픽수.nr_topics]
토픽 번호를 정하는 것은 ①~④ 이고, ⑤~⑦ 은 이름표(대표 단어)만 바꾼다.

실행마다 쓴 매개변수·라이브러리 버전·입력 크기를 *_manifest.json 으로 남긴다 (write_manifest).
"""
import copy
import datetime
import hashlib
import json
import os
import platform
import shutil

import numpy as np

import common as C

PARAMS_DIR = "_params"
PARAMS_FILE = "topic_params.json"


def params_path(out_root):
    d = os.path.join(out_root, PARAMS_DIR)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, PARAMS_FILE)
    if not os.path.exists(p):
        shutil.copy(os.path.join(C.SKILL_DIR, "references", "topic_params_default.json"), p)
    return p


def load(out_root, path=None):
    """topic_params.json (없으면 기본값을 복사해서 만든다). path 를 주면 그 파일을 읽는다."""
    with open(path or params_path(out_root), encoding="utf-8") as f:
        return json.load(f)


def get(p, key):
    """'UMAP.n_neighbors' 처럼 점으로 구분한 키."""
    sec, k = key.split(".", 1)
    return p[sec][k]


def with_value(p, key, value):
    q = copy.deepcopy(p)
    sec, k = key.split(".", 1)
    q[sec][k] = value
    return q


def section_hash(p, *sections):
    """구역 값(설명 제외)의 짧은 해시. 캐시 파일 이름에 쓴다."""
    body = {s: {k: v for k, v in p[s].items() if k != "설명"} for s in sections}
    return hashlib.md5(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:8]


def docs_from(df, p):
    col = get(p, "임베딩.text")
    return df[col].where(df[col] != "", df["customer_text"]).tolist()


def min_cluster_size(p, n, pooled=False):
    h = p["HDBSCAN"]
    if pooled:
        return int(h["pooled_min_cluster_size"])
    if h["min_cluster_size"] == "auto":
        return max(int(h["auto_min"]), n // int(h["auto_divisor"]))
    return int(h["min_cluster_size"])


def reduce(emb, p):
    """③ UMAP 차원 축소."""
    from umap import UMAP
    u = p["UMAP"]
    return UMAP(n_neighbors=u["n_neighbors"], n_components=u["n_components"], min_dist=u["min_dist"],
                metric=u["metric"], random_state=u["seed"]).fit_transform(emb)


def emb_fingerprint(emb):
    """임베딩 내용 지문 (대화 번호가 같아도 입력 텍스트가 바뀌면 달라진다)"""
    return hashlib.md5(np.ascontiguousarray(emb, dtype=np.float32).tobytes()).hexdigest()[:8]


def reduce_cached(emb, p, cache_dir, tag, ids, refit=False, legacy=None):
    """UMAP 결과를 cache_dir/<tag>_umap_<설정 해시>.npy 에 저장하고 재사용한다.
    재사용 조건: 같은 UMAP 설정, 같은 대화 목록, 같은 임베딩 내용(지문). 지문은 _ids.txt 첫 줄에 적는다.
    legacy: 해시 이름 이전에 쓰던 캐시 파일(경로, ids 경로). 대화 목록이 같으면 새 이름으로 옮긴다 (지문은 그때 기록)."""
    h = section_hash(p, "UMAP")
    fp = emb_fingerprint(emb)
    path = os.path.join(cache_dir, f"{tag}_umap_{h}.npy")
    ids_path = path.replace(".npy", "_ids.txt")
    if legacy and not os.path.exists(path) and all(os.path.exists(x) for x in legacy):
        old = open(legacy[1], encoding="utf-8").read().split("\n")[1:]          # 예전 csv: 첫 줄 헤더
        if [x for x in old if x] == list(ids):
            shutil.move(legacy[0], path)
            os.remove(legacy[1])
            open(ids_path, "w", encoding="utf-8").write("\n".join([f"#emb={fp}"] + list(ids)))
    if not refit and os.path.exists(path) and os.path.exists(ids_path):
        lines = open(ids_path, encoding="utf-8").read().split("\n")
        if lines and lines[0] == f"#emb={fp}" and lines[1:] == list(ids):
            return np.load(path), path, True
    red = reduce(emb, p)
    np.save(path, red)
    open(ids_path, "w", encoding="utf-8").write("\n".join([f"#emb={fp}"] + list(ids)))
    return red, path, False


def cluster(reduced, p, mcs):
    """④ HDBSCAN 밀도 군집. 반환: 라벨 배열 (-1 = 이상치)."""
    return cluster_model(p, mcs).fit_predict(reduced)


def cluster_model(p, mcs):
    from hdbscan import HDBSCAN
    h = p["HDBSCAN"]
    return HDBSCAN(min_cluster_size=mcs, min_samples=h["min_samples"], metric=h["metric"],
                   cluster_selection_method=h["cluster_selection_method"], prediction_data=True)


def tokenizer(p, utt_paths):
    """⑤ kiwi 명사 토큰화 함수. kiwi 는 처음 호출할 때 만든다 (메모리)."""
    from s2_explore import MASK_RE, STOP, build_kiwi
    from kiwipiepy import Kiwi
    w = p["단어"]
    pos, min_len = set(w["pos"]), int(w["min_len"])
    holder = []

    def tok(text):
        if not holder:
            holder.append(build_kiwi(utt_paths)[0] if w["user_dict"] else Kiwi())
        return [t.form for t in holder[0].tokenize(text)
                if t.tag in pos and len(t.form) >= min_len and t.form not in STOP and not MASK_RE.search(t.form)]
    return tok


def vectorizer(p, tok):
    """⑥ CountVectorizer (c-TF-IDF 입력)."""
    from sklearn.feature_extraction.text import CountVectorizer
    return CountVectorizer(tokenizer=tok, token_pattern=None, lowercase=False, min_df=int(p["단어"]["min_df"]))


def fit_bertopic(docs, reduced, p, mcs, tok):
    """③에서 줄인 좌표를 받아 ④~⑧을 BERTopic 으로 수행한다. 반환: (토픽 번호 list, BERTopic 모델)."""
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    nr = p["토픽수"]["nr_topics"]
    tm = BERTopic(
        language="multilingual",   # 기본값 english 는 단어 추출 전에 한글을 지운다
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=cluster_model(p, mcs),
        vectorizer_model=vectorizer(p, tok),
        top_n_words=int(p["단어"]["top_n"]),
        nr_topics=nr,
        calculate_probabilities=False,
    )
    topics, _ = tm.fit_transform(docs, reduced)
    return topics, tm


def versions():
    out = {"python": platform.python_version()}
    for m in ["bertopic", "umap", "hdbscan", "sentence_transformers", "kiwipiepy", "sklearn", "numpy", "torch"]:
        try:
            out[m] = getattr(__import__(m), "__version__", "?")
        except Exception:
            out[m] = "없음"
    return out


def write_manifest(path, step, p, **extra):
    """실행 기록: 단계, 시각, 매개변수 전체, 라이브러리 버전, 그 밖의 값(입력 수, 토픽 수, 캐시 사용 여부 등)."""
    m = {"step": step, "time": datetime.datetime.now().isoformat(timespec="seconds"),
         "params": p, "versions": versions(), **extra}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2, default=str)
    return path
