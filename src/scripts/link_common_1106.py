"""연결 근거·평가 공통 도구 (2026-11-06). link_evidence_1106.py, link_eval_holdout_1106.py 가 쓴다."""
import os
import re

import numpy as np
import pandas as pd

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
MENU_TXT = os.path.join(ROOT, "_메뉴", "우리은행_전체메뉴_1106.txt")
# 카드 업무는 우리카드 홈페이지 전체메뉴를 쓴다 (2026-11-07 사용자 결정). 구간 이름 앞에 "우리카드 "를 붙인다 (우리카드 개인 > MY > …)
CARD_TXT = os.path.join(ROOT, "_메뉴", "우리카드_전체메뉴_1107.txt")
MENU_FILES = [(MENU_TXT, ""), (CARD_TXT, "우리카드 ")]
is_corp_section = lambda sec: bool(re.search(r"기업|가맹점", sec))   # 법인·기업 소주제에서만 쓰는 구간
CATS = ["사고_및_보상_문의", "상품_가입_및_해지", "이체출금대출서비스", "잔고_및_거래내역"]
norm = lambda s: re.sub(r"[^가-힣A-Za-z0-9]", "", s)


def bigr(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def sim(a, b):
    """글자 바이그램 코사인 (menu_map_candidates_1106.py 와 같은 식)"""
    x, y = bigr(a), bigr(b)
    return len(x & y) / np.sqrt(len(x) * len(y)) if x and y else 0.0


def load_nodes(files=None):
    """크롤링 메뉴의 모든 항목: path = '구간 > … > 항목' (연결표 경로와 같은 표기). 기본은 우리은행 + 우리카드"""
    nodes = []
    for path, prefix in (files or MENU_FILES):
        stack, section = [], ""
        for line in open(path, encoding="utf-8"):
            if line.startswith("#") and not line.startswith("## ") or not line.strip():
                continue
            if line.startswith("## "):
                section, stack = prefix + line[3:].strip(), []
                continue
            depth = (len(line) - len(line.lstrip(" "))) // 2
            stack = stack[:depth] + [line.strip()]
            nodes.append({"section": section, "path": " > ".join([section] + stack), "leaf": stack[-1]})
    return nodes


def related(p, q):
    """같은 항목이거나 한쪽이 다른 쪽의 위·아래 단계"""
    return p == q or p.startswith(q + " > ") or q.startswith(p + " > ")


def agent_labels(row):
    """상담사가 말한 메뉴 이름들: 도착 메뉴 + 경로의 마지막 칸"""
    labs = [x for x in str(row["target_labels"]).split(" | ") if x]
    labs += [p.split(" → ")[-1] for p in str(row["paths"]).split(" | ") if p]
    return list(dict.fromkeys(l.strip() for l in labs if l.strip()))


# 너무 일반적이라 기능을 가리키지 못하는 안내 (평가에서 뺀다)
GENERIC = {"서식", "이벤트", "상품 가입", "메뉴", "홈페이지", "전체메뉴", "고객센터", "마이페이지", "MY", "로그인", "공지사항", "앱", "어플",
           "인터넷뱅킹", "모바일뱅킹", "스마트뱅킹", "조회", "신청", "변경", "kr"}


def informative(lab):
    return norm(lab) not in {norm(g) for g in GENERIC} and len(norm(lab)) >= 3


def load_md():
    md = pd.read_csv(os.path.join(ROOT, "_시안", "menu_dictionary.csv"), dtype=str).fillna("")
    return md


def load_assign():
    DS = pd.read_csv(os.path.join(ROOT, "_사건트리", "dialog_subtopic.csv"), dtype={"dialog_id": str})
    HO = pd.read_csv(os.path.join(ROOT, "_동작", "holdout_split.csv"), dtype=str)
    return DS, HO
