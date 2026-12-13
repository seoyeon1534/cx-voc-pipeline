"""2-2 떼어 둔 대화로 연결 적중률 (2026-11-06). 결과: _메뉴/연결적중_떼어둔대화.md, .csv

떼어 둔 대화(holdout 20%) 중 상담사가 메뉴 위치를 안내한 대화(menu_dictionary.csv)를 정답 출처로 쓴다.
이 대화들은 소주제·동작 정의, 메뉴 연결 근거, 대표 예시 어디에도 쓰지 않았다.
- 상담사 안내는 여러 금융사의 앱·홈페이지 메뉴 이름이라 우리은행 메뉴와 이름이 다르다. 그래서 '같은 기능인가'를 이름 유사도로 본다:
  상담사가 말한 메뉴 이름(도착 메뉴·경로 마지막 칸) 중 하나와, 우리 연결 메뉴 경로의 한 칸이 글자 바이그램 유사도 0.5 이상이면 '맞음'.
- '이벤트', '서식', '상품 가입'처럼 기능을 가리키지 못하는 안내만 있는 대화는 평가에서 뺀다 (개수는 밝힌다).
- 우리 장치의 답 = 그 대화가 배정된 소주제의 하려는 일들이 연결한 메뉴 전부 (나눈 소주제는 둘 다).
  소주제가 없는 대화(토픽 없음)는 '장치가 보낼 곳 없음'으로 따로 센다. 메뉴가 없는 일(앱 메뉴 없음·다른 기관)도 따로 센다.
- 기준선: 고객 첫 두 발화를 메뉴 항목 이름과 바로 맞춰 가장 비슷한 메뉴 1개 (지금 은행 메뉴 이름으로 찾는 것과 같음).
"""
import os

import numpy as np
import pandas as pd

from link_common_1106 import ROOT, agent_labels, bigr, informative, load_assign, load_md, load_nodes, sim

# '다름' 20건을 Claude 가 읽고 나눈 판정 (사람 확인 권장). 키 = dialog_id
MANUAL = {
    "A17329": ("기능 같음", "상담사 '적금 가입' ↔ 우리 '예금신규가입': 같은 가입 메뉴"),
    "A29916": ("기능 같음", "상담사 '장기보험료납입' ↔ 우리 '계속/선납보험료 입금'"),
    "A29972": ("기능 같음", "상담사 '중도상환' ↔ 우리 '원금상환/약정해지'"),
    "A4652": ("기능 같음", "상담사 '1회용 무카드 출금' ↔ 우리 'ATM현금출금계좌등록'"),
    "A17641": ("비슷함", "뱅크사인 이용신청 ↔ 공동인증서 발급안내: 같은 인증서 안내 묶음"),
    "A29917": ("비슷함", "보험료 카드 결제 질문에 상담사는 '보험계약조회', 우리는 '보험료 입금'"),
    "A6317": ("비슷함", "이체 내역 문의: 상담사 '거래내역' ↔ 우리 '이체결과조회'"),
    "A29826": ("비슷함", "인터넷뱅킹 등록: 상담사는 등록 중 단계(OTP·신분증), 우리는 가입 메뉴"),
    "A17650": ("소주제 배정 틀림", "'압류 계좌에 입금 가능?'이 'ATM 출금·입금이 안 될 때'로 감"),
    "A17942": ("소주제 배정 틀림", "'증권계좌 출금가능금액'이 'ATM 출금·입금이 안 될 때'로 감"),
    "A7276": ("소주제 배정 틀림", "'이체가 안 된대요'가 ATM으로 감 (로그인·이체 오류가 맞음)"),
    "A29855": ("소주제 배정 틀림", "'인증서 유효기간 지남'이 로그인 오류로 감 (인증서 갱신이 맞음)"),
    "A32395": ("소주제 배정 틀림", "'지로 인터넷 납부'가 '인터넷 대출 신청'으로 감 (공과금)"),
    "A14407": ("소주제 배정 틀림", "'통장거래내역 문의'가 '송금한 계좌 확인'으로 감 (거래내역 조회가 맞음)"),
    "A20249": ("소주제 배정 틀림", "'보장받은 내역 조회'가 '보험 가입 상담'으로 감 (가입한 보험 확인이 맞음)"),
    "A29850": ("연결 보완 필요", "인증서 비밀번호 5회 오류: 상담사는 인증서 재발급으로 안내, 우리 연결은 이용자 비밀번호 오류해제만 있음"),
    "A29919": ("연결 보완 필요", "이체한도 올리기: 상담사는 디지털OTP 등록으로 안내, 우리 연결은 '조회/축소'만 있음"),
    "A29736": ("비교 어려움", "보험사 고유 메뉴(가입경력인정)라 은행 메뉴와 비교 불가"),
    "A18511": ("비교 어려움", "앱 송금 수수료 질문에 상담사 안내가 '해외송금'으로 질문과 어긋남"),
    # 카드: 우리카드 메뉴로 연결한 뒤 다시 판정 (2026-11-07)
    "A7180": ("기능 같음", "카드 할부 내역 확인: 상담사 '나의 카드' ↔ 우리 '우리카드 MY > 카드이용내역 > 이용내역'"),
    "A30461": ("소주제 배정 틀림", "'신용카드 발급기준 조회'가 '현금서비스·카드론·리볼빙'으로 감 (카드 발급이 맞음)"),
}

nodes = load_nodes()
BI = pd.read_csv(os.path.join(ROOT, "_메뉴", "하려는일_연결표.csv"), dtype=str).fillna("")
DS, HO = load_assign()
md = load_md().merge(HO.loc[HO["split"] == "떼어둠", ["category", "dialog_id"]], on=["category", "dialog_id"])
md = md.merge(DS[["category", "dialog_id", "번호"]].astype({"번호": str}), on=["category", "dialog_id"], how="left").fillna({"번호": ""})
sub_paths = BI.groupby("소주제번호")["메뉴경로"].apply(lambda s: [p.strip() for x in s for p in x.split(";") if p.strip()]).to_dict()
sub_state = BI.groupby("소주제번호")["상태"].first().to_dict()
sub_name = BI.groupby("소주제번호")["소주제"].first().to_dict()
nb = [bigr(n["leaf"]) for n in nodes]


def match(labels, menu_paths):
    best, pair = 0.0, ("", "")
    for lab in labels:
        for p in menu_paths:
            for seg in p.split(" > ")[1:]:
                s = sim(lab, seg)
                if s > best:
                    best, pair = s, (lab, p)
    return best, pair


rows = []
for _, r in md.iterrows():
    labs = [l for l in agent_labels(r) if informative(l)]
    sub = r["번호"]
    # 기준선: 고객 말 → 이름이 가장 비슷한 메뉴 1개
    cb = bigr(r["first2_customer"] or r["first_customer"])
    j = int(np.argmax([len(cb & x) / np.sqrt(len(cb) * max(len(x), 1)) if cb else 0 for x in nb]))
    base_path = nodes[j]["path"]
    row = {"category": r["category"], "dialog_id": r["dialog_id"], "고객발화": r["first_customer"][:80], "상담사안내": " | ".join(agent_labels(r)),
           "평가대상": bool(labs), "소주제": sub_name.get(sub, "(토픽 없음)") if sub else "(토픽 없음)", "상태": sub_state.get(sub, ""),
           "우리연결": " ; ".join(sub_paths.get(sub, [])), "기준선메뉴": base_path}
    if not labs:
        row["결과"] = "제외(일반적 안내)"
    elif not sub:
        row["결과"] = "소주제 없음"
    elif not sub_paths.get(sub):
        row["결과"] = "메뉴 없는 일"
    else:
        s, (lab, p) = match(labs, sub_paths[sub])
        row.update({"유사도": round(s, 2), "맞은쌍": f"{lab} ↔ {p}" if s >= 0.5 else "", "결과": "맞음" if s >= 0.5 else "다름"})
    if labs:
        sb, _ = match(labs, [base_path])
        row["기준선유사도"] = round(sb, 2)
        row["기준선결과"] = "맞음" if sb >= 0.5 else "다름"
    rows.append(row)
R = pd.DataFrame(rows)
# 이 대화의 상담사 안내를 보고 연결표에 메뉴를 더했다 (2026-11-07). 같은 대화로 맞았다고 세면 점수가 부풀므로 적중에서 뺀다.
# 2026-11-07 제안 B·D 도 이 대화들(A32395 지로, A29855 인증서 만료)을 근거로 삼았으므로 같은 이유로 적중에서 뺀다.
FIXED_FROM_HOLDOUT = {"A29919": "연결 보완 필요", "A29850": "연결 보완 필요", "A32395": "소주제 배정 틀림", "A29855": "소주제 배정 틀림"}
R["Claude판정"] = [(FIXED_FROM_HOLDOUT[d] if d in FIXED_FROM_HOLDOUT else "이름 일치" if x == "맞음" else MANUAL.get(d, ("", ""))[0])
                 for x, d in zip(R["결과"], R["dialog_id"])]
R.loc[R["dialog_id"].isin(FIXED_FROM_HOLDOUT) & R["결과"].isin(["맞음", "다름"]), "결과"] = "다름"
R["판정이유"] = [MANUAL.get(d, ("", ""))[1] for d in R["dialog_id"]]
R.loc[R["dialog_id"].isin(FIXED_FROM_HOLDOUT), "판정이유"] = R.loc[R["dialog_id"].isin(FIXED_FROM_HOLDOUT), "판정이유"] + " [이 대화를 보고 고침 → 고친 뒤 결과는 적중으로 세지 않음]"
R.to_csv(os.path.join(ROOT, "_메뉴", "연결적중_떼어둔대화.csv"), index=False, encoding="utf-8-sig")

ev = R[R["결과"].isin(["맞음", "다름"])]
cnt = R["결과"].value_counts()
bl = R[R["결과"].isin(["맞음", "다름"])]["기준선결과"].value_counts()
L = ["# 떼어 둔 대화로 본 연결 적중률 (2026-11-06)", "",
     "스크립트: `_scripts/link_eval_holdout_1106.py` (방법은 맨 위 설명).", "",
     f"- 떼어 둔 대화 중 상담사가 메뉴를 안내한 대화 {len(R)}건.",
     f"- 평가에서 뺀 것: 일반적 안내만 있음 {cnt.get('제외(일반적 안내)', 0)}건, 소주제 없음(토픽 없음) {cnt.get('소주제 없음', 0)}건, 메뉴 없는 일 {cnt.get('메뉴 없는 일', 0)}건.",
     f"- **평가 대상 {len(ev)}건 중 우리 연결이 상담사 안내와 같은 기능: {cnt.get('맞음', 0)}건 ({cnt.get('맞음', 0) / max(len(ev), 1):.0%})**.",
     f"- 같은 {len(ev)}건에서 기준선(고객 말 → 메뉴 이름이 가장 비슷한 1개): {bl.get('맞음', 0)}건 ({bl.get('맞음', 0) / max(len(ev), 1):.0%}).", "",
     "",
     "## '다름'을 읽고 나눈 판정 (Claude, 사람 확인 권장)", "",
     "| 판정 | 건수 | 뜻 |", "|---|---|---|"] + [
     f"| {k} | {int((ev['Claude판정'] == k).sum())} | {v} |" for k, v in [
         ("이름 일치", "자동 판정 '맞음'"), ("기능 같음", "이름은 달라도 같은 메뉴 기능"), ("비슷함", "같은 묶음의 이웃 메뉴"),
         ("소주제 배정 틀림", "대화가 다른 소주제로 감 (토픽 단계 오류) → 연결표가 아니라 소주제 배정 문제"),
         ("연결 보완 필요", "소주제는 맞는데 그 일의 메뉴가 연결표에 빠짐 (2건 모두 2026-11-07 연결표에 더함. 이 대화로 고쳤으므로 적중으로 세지 않음)"), ("비교 어려움", "보험사 고유 메뉴·상담사 안내가 질문과 어긋남·카드")]] + [
     "",
     f"- 기능까지 같음(이름 일치 + 기능 같음): {int(ev['Claude판정'].isin(['이름 일치', '기능 같음']).sum())}/{len(ev)} "
     f"({ev['Claude판정'].isin(['이름 일치', '기능 같음']).mean():.0%}), 비슷함까지: {int(ev['Claude판정'].isin(['이름 일치', '기능 같음', '비슷함']).sum())}/{len(ev)} "
     f"({ev['Claude판정'].isin(['이름 일치', '기능 같음', '비슷함']).mean():.0%}).",
     f"- 틀린 원인은 주로 소주제 배정({int((ev['Claude판정'] == '소주제 배정 틀림').sum())}건)이고, 연결표 자체가 빠진 것은 {int((ev['Claude판정'] == '연결 보완 필요').sum())}건.",
     "",
     "주의: 건수가 적고, 상담사 안내는 다른 금융사 메뉴 이름이라 '같은 기능' 판정이 이름 유사도에 기댄다. 아래 표에서 '다름'을 사람이 한 번 보는 것을 권한다.", "",
     "| 결과 | Claude 판정 | 고객 첫 발화 | 상담사 안내 | 소주제 | 우리 연결 | 맞은 쌍 또는 판정 이유 |", "|---|---|---|---|---|---|---|"]
for r in R.sort_values(["결과", "Claude판정"]).itertuples():
    L.append(f"| {r.결과} | {r.Claude판정} | {r.고객발화[:45]} | {r.상담사안내[:50]} | {r.소주제} | {str(r.우리연결)[:60]} | {(getattr(r, '맞은쌍', '') or '') or r.판정이유} |")
open(os.path.join(ROOT, "_메뉴", "연결적중_떼어둔대화.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[3:8])); print(ev["Claude판정"].value_counts().to_dict())
