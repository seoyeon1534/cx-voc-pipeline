"""1-4 토픽 모델 매개변수 고정 (2026-11-07). 결과: _params/topic_params_고정_v1.json, _params/고정_manifest_v1.json

- 지금 _params/topic_params.json 을 그대로 복사해 고정본으로 둔다 (민감도 실험 뒤 바꾸지 않기로 함).
- manifest 에 설정 지문, 3단계 임베딩 지문, 토픽 배정·소주제·연결표 파일 지문(md5), 라이브러리 버전, 민감도 보고서 경로를 적는다.
- 재현 확인: 민감도 실험의 기준 실행(pooled, seed 42) 토픽 배정과 지금 쓰는 _사건트리/pooled_dialogs.csv 의 ptopic 이 같은지 ARI 로 본다.
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

SK = r"C:\Users\USER\.claude\skills\callcenter-voc\scripts"
sys.path.insert(0, SK)
import topic_params as TP  # noqa: E402
from sx_sensitivity import load_scope  # noqa: E402

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
PD = os.path.join(ROOT, "_params")
SRC = os.path.join(PD, "topic_params.json")
DST = os.path.join(PD, "topic_params_고정_v1.json")
assert not os.path.exists(DST), "이미 고정본이 있습니다. 새 버전은 _v2 로 만드세요."
shutil.copyfile(SRC, DST)
p = TP.load(ROOT, DST)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# 재현 확인
df, dirs = load_scope(ROOT, "pooled")
emb = np.vstack([np.load(os.path.join(d, "embeddings.npy")) for _, d in dirs])
SX = os.path.join(ROOT, "_검토", "민감도", "pooled")
runs = pd.read_csv(os.path.join(SX, "runs.csv"))
fid = runs[(runs["factor"] == "(기준)") & (runs["seed"] == p["UMAP"]["seed"])]["file_id"].iloc[0]
lab = np.load(os.path.join(SX, "labels", f"{fid}.npy"))
cur = pd.read_csv(os.path.join(ROOT, "_사건트리", "pooled_dialogs.csv"), dtype=str)
cur_map = dict(zip(zip(cur["category"], cur["dialog_id"]), cur["ptopic"].astype(int)))
cur_lab = np.array([cur_map.get((c, d), -999) for c, d in zip(df["category"], df["dialog_id"])])
miss = int((cur_lab == -999).sum())
ari = adjusted_rand_score(cur_lab, lab)
same = float(np.mean(cur_lab == lab))

files = {k: os.path.join(ROOT, v) for k, v in {
    "토픽 배정 (통합)": r"_사건트리\pooled_dialogs.csv",
    "소주제 v2.1": r"_사건트리\subtopic_v2.csv",
    "대화-소주제 배정": r"_사건트리\dialog_subtopic.csv",
    "떼어 둔 대화": r"_동작\holdout_split.csv",
    "하려는 일 연결표": r"_메뉴\하려는일_연결표.csv",
}.items()}
m = {
    "고정본": "topic_params_고정_v1.json",
    "고정일": "2026-11-07",
    "설정_지문": {s: TP.section_hash(p, s) for s in ["임베딩", "UMAP", "HDBSCAN", "단어", "토픽수"]},
    "설정_파일_md5": md5(DST),
    "임베딩_지문(3단계, 4개 카테고리 합침)": TP.emb_fingerprint(emb),
    "대화_수": int(len(df)),
    "파일_md5": {k: md5(v) for k, v in files.items()},
    "파일_경로": {k: os.path.relpath(v, ROOT) for k, v in files.items()},
    "재현_확인": {"민감도_기준실행": fid, "pooled_dialogs_없는_대화": miss, "ARI": round(float(ari), 4),
                "같은_번호_비율": round(same, 4),
                "설명": "ARI 1 이면 민감도 기준 실행이 지금 쓰는 토픽 배정을 그대로 재현한다. 번호는 실행마다 달라질 수 있어 ARI 로 본다."},
    "민감도_보고서": [os.path.join("_검토", "민감도", s, "report.md") for s in ["pooled", "잔고", "이체", "상품", "사고"]],
    "선택_근거": "_params/매개변수_선택근거.md",
    "versions": TP.versions(),
}
json.dump(m, open(os.path.join(PD, "고정_manifest_v1.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(m["재현_확인"], ensure_ascii=False), m["임베딩_지문(3단계, 4개 카테고리 합침)"], m["대화_수"])
