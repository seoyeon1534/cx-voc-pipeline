"""앞말 오염 점검 (2026-11-08). 결과: _검토/앞말오염_점검_1108.md, _검토/앞말오염_표본_1108.csv

앞말 규칙(skill common.strip_preamble)은 고객 발화마다 앞쪽의 인사·잡담·신원 문장을 잘라 낸다. 두 방향을 본다.
- 과잉(용건을 잘라 먹음): 잘린 문장 안에 금융 내용어가 있는 경우. 발화가 통째로 잘려 노이즈가 된 경우 포함.
- 잔여(앞말이 남음): 분석에 쓰는 '첫 두 고객 발화'(first2_customer)의 맨 앞 문장이 내용어 없는 짧은 말이거나,
  둘째 발화가 맞장구뿐인 경우(꼬리 잡음).
- 영향: 통합 토픽 대표 단어에 앞말이 남았는지, 잔여가 있는 대화의 토픽 배정률.
표본(과잉 후보·잔여 후보 각 40건, seed 1108)은 Claude 가 읽고 판정해 csv 에 적는다 (사람 검증 아님).
"""
import os
import re
import sys

import pandas as pd

sys.path.insert(0, r"C:\Users\USER\.claude\skills\callcenter-voc\scripts")
from common import _SENT_SPLIT, preamble_rule, strip_preamble  # noqa: E402

ROOT = r"F:\022.민원(콜센터) 질의-응답 데이터\02.분석"
CATS = ["사고_및_보상_문의", "상품_가입_및_해지", "이체출금대출서비스", "잔고_및_거래내역"]
OUT = os.path.join(ROOT, "_검토")
# 금융 내용어 (규칙의 _CONTENT 보다 넓게)
CONTENT = re.compile(r"보험|카드|대출|통장|계좌|이체|송금|인증|청구|해지|가입|잔액|잔고|증명|출금|입금|펀드|연금|적금|예금|분실|"
                     r"수수료|한도|이자|금리|보상|사고|진단|수술|입원|병원|OTP|비밀번호|비번|앱|어플|인터넷|뱅킹|환전|외화|해외|"
                     r"청약|담보|상환|연체|압류|신용|체크|현금|ATM|수표|도장|명의|주소|공과금|세금|보장|약관|만기|환급|해약|납입|보험료|거래|내역|주식|증권|상품권|자동화기기|송금|돈|금액|원|이체|결제|조회|발급|재발급|변경|신청")
REACT = re.compile(r"^(?:[아어오네예응음흠]+[.,!~ ]*)*(?:네|예|아니요|아니오|그렇군요|그렇습니까|그래요|알겠습니다|알겠어요|감사합니다|고맙습니다|"
                   r"다행이네요|다행입니다|그렇습니다|맞아요|맞습니다|좋아요|좋습니다|네 그렇습니다|네, 그렇습니다|없습니다|있습니다|"
                   r"아 그렇군요|아 네|잠시만요|잠깐만요)?[.,!?~ ]*$")

U = pd.concat([pd.read_csv(os.path.join(ROOT, c, "utterances.csv"), dtype=str).assign(category=c) for c in CATS]).fillna("")
U["문장번호"] = U["문장번호"].astype(int)
C = U[(U["화자"] == "고객")].sort_values(["category", "dialog_id", "문장번호"])

over, rule_n = [], {}
n_utt = n_cut_utt = 0
for (cat, did), g in C.groupby(["category", "dialog_id"], sort=False):
    k = 0
    for _, u in g.iterrows():
        rest, cut = strip_preamble(u["발화"])
        if not cut and u["노이즈"] == "1":
            continue  # 원래 노이즈(발화 전체가 인사)
        n_utt += 1
        if cut:
            n_cut_utt += 1
            for r, s in cut:
                rule_n[r] = rule_n.get(r, 0) + 1
                if CONTENT.search(s):
                    over.append({"category": cat, "dialog_id": did, "고객발화순서": k + 1, "규칙": r, "잘린문장": s, "남은발화": rest,
                                 "통째로잘림": not rest})
        if rest:
            k += 1
        if k >= 2:
            break
O = pd.DataFrame(over)

D = pd.concat([pd.read_csv(os.path.join(ROOT, c, "dialogs.csv"), dtype=str, usecols=["dialog_id", "first_customer", "first2_customer"]).assign(category=c) for c in CATS]).fillna("")


def lead(t):
    s = [x for x in _SENT_SPLIT.split(t.strip()) if x]
    return s[0] if s else ""


D["맨앞문장"] = D["first_customer"].map(lead)
D["앞_잔여"] = [bool(s) and len(s) <= 20 and not CONTENT.search(s) for s in D["맨앞문장"]]
D["둘째발화"] = [f2[len(f1):].strip() if f2.startswith(f1) else "" for f1, f2 in zip(D["first_customer"], D["first2_customer"])]
D["꼬리_맞장구"] = [bool(x) and bool(REACT.match(x)) for x in D["둘째발화"]]

# 토픽 배정 (통합)
P = pd.read_csv(os.path.join(ROOT, "_사건트리", "pooled_dialogs.csv"), dtype=str)
P["cat"] = P["category"].str.replace(" ", "_")
tk = dict(zip(zip(P["cat"], P["dialog_id"]), P["ptopic"]))
D["ptopic"] = [tk.get((c, d), "") for c, d in zip(D["category"], D["dialog_id"])]
D["토픽있음"] = D["ptopic"].map(lambda x: x not in ("", "-1"))
TI = pd.read_csv(os.path.join(ROOT, "_사건트리", "pooled_topic_info.csv"), dtype=str).fillna("")
rep_col = "top_words"
PRE_W = re.compile(r"안녕|수고|고생|감사|여보세요|반갑|알겠|그렇군|문의드|궁금한")
pre_topics = TI[TI[rep_col].str.contains(PRE_W)]

# 표본
smp_o = O.sample(min(40, len(O)), random_state=1108).assign(구분="과잉 후보")
R = D[D["앞_잔여"]]
smp_r = R.sample(min(40, len(R)), random_state=1108)[["category", "dialog_id", "맨앞문장", "first2_customer", "토픽있음"]].assign(구분="잔여 후보")
SMP = pd.concat([smp_o, smp_r], ignore_index=True)
SMP["판정"] = ""
SMP["판정이유"] = ""
smp_path = os.path.join(OUT, "앞말오염_표본_1108.csv")
if not os.path.exists(smp_path):  # 판정을 적은 뒤에는 덮어쓰지 않는다
    SMP.to_csv(smp_path, index=False, encoding="utf-8-sig")
O.to_csv(os.path.join(OUT, "앞말오염_과잉후보_전체_1108.csv"), index=False, encoding="utf-8-sig")

stats = {
    "고객 발화(첫 두 개까지)": n_utt, "앞말이 잘린 발화": n_cut_utt, "규칙별 잘린 문장": rule_n,
    "과잉 후보(잘린 문장에 내용어)": len(O), "그중 발화가 통째로 잘림": int(O["통째로잘림"].sum()) if len(O) else 0,
    "과잉 후보 규칙별": O["규칙"].value_counts().to_dict() if len(O) else {},
    "대화": len(D), "맨앞 잔여 후보": int(D["앞_잔여"].sum()), "둘째 발화 맞장구 꼬리": int(D["꼬리_맞장구"].sum()),
    "토픽 있음 비율 (잔여 후보 / 아님)": (round(D.loc[D["앞_잔여"], "토픽있음"].mean(), 3), round(D.loc[~D["앞_잔여"], "토픽있음"].mean(), 3)),
    "토픽 있음 비율 (꼬리 맞장구 / 아님)": (round(D.loc[D["꼬리_맞장구"], "토픽있음"].mean(), 3), round(D.loc[~D["꼬리_맞장구"], "토픽있음"].mean(), 3)),
    "대표 단어에 앞말이 든 통합 토픽": len(pre_topics),
}
for k, v in stats.items():
    print(k, v)
print("\n맨앞 잔여 문장 상위", D.loc[D["앞_잔여"], "맨앞문장"].value_counts().head(25).to_dict())
print("\n꼬리 맞장구 상위", D.loc[D["꼬리_맞장구"], "둘째발화"].value_counts().head(15).to_dict())
print("\n앞말 대표 단어 토픽", pre_topics[[rep_col]].head(10).to_string())
