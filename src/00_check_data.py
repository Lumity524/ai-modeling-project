# 00_check_data.py
# 목적: 원본 엑셀 파일을 "구경만" 하는 코드입니다.
#       분할, 전처리, 값 수정은 하지 않고 데이터 상태만 화면에 보여줍니다.

from pathlib import Path

import pandas as pd

# 이 파일(src/00_check_data.py)의 한 단계 위 폴더가 프로젝트 폴더입니다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_DIR / "data" / "raw" / "default of credit card clients.xls"

TARGET = "default payment next month"  # 정답 열 (다음 달 연체 여부)
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # 월별 상환 상태
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]  # 월별 청구 금액
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]  # 월별 실제 갚은 금액

# 데이터 설명서에 적힌 "있어야 하는 값"
ALLOWED = {
    "EDUCATION": {1, 2, 3, 4},
    "MARRIAGE": {1, 2, 3},
}
for col in PAY_COLS:
    ALLOWED[col] = {-1} | set(range(1, 10))  # -1, 1~9


def title(text):
    """보기 좋게 제목 줄을 출력하는 함수"""
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


# 첫 줄은 X1~X23 같은 가짜 이름이라서, 두 번째 줄(header=1)을 열 이름으로 씁니다.
df = pd.read_excel(RAW_PATH, header=1)

# 1. 행·열 개수
title("1. 행·열 개수")
print(f"행: {df.shape[0]}개, 열: {df.shape[1]}개")

# 2. 열 이름과 자료형
title("2. 열 이름과 자료형")
print(df.dtypes.to_string())

# 3. 결측값(비어 있는 칸) 개수
title("3. 열별 결측값 개수")
missing = df.isna().sum()
print(missing.to_string())
total_missing = int(missing.sum())
print(f"\n전체 결측값 합계: {total_missing}")

# 4. 정답 열의 값별 개수와 비율
title(f"4. '{TARGET}' 값별 개수와 비율")
counts = df[TARGET].value_counts().sort_index()
ratios = df[TARGET].value_counts(normalize=True).sort_index()
print(pd.DataFrame({"개수": counts, "비율(%)": (ratios * 100).round(2)}).to_string())

# 5. 나이 범위
title("5. AGE 최솟값·최댓값")
age_min, age_max = int(df["AGE"].min()), int(df["AGE"].max())
print(f"최솟값: {age_min}세, 최댓값: {age_max}세")

# 6. 범주형 열의 값별 개수
title("6. SEX, EDUCATION, MARRIAGE, PAY 열의 값별 개수")
for col in ["SEX", "EDUCATION", "MARRIAGE"] + PAY_COLS:
    print(f"\n[{col}]")
    print(df[col].value_counts().sort_index().to_string())

# 7. 금액 열의 최솟값·최댓값·평균
title("7. 금액 열 최솟값·최댓값·평균")
money_cols = ["LIMIT_BAL"] + BILL_COLS + PAY_AMT_COLS
summary = df[money_cols].agg(["min", "max", "mean"]).T
summary.columns = ["최솟값", "최댓값", "평균"]
print(summary.round(1).to_string())

# 8. 설명서 범위를 벗어난 값 정리
title("8. 설명서 범위를 벗어난 값 (열 이름, 값, 개수)")
rows = []
for col, allowed in ALLOWED.items():
    bad = df.loc[~df[col].isin(allowed), col].value_counts().sort_index()
    for value, n in bad.items():
        rows.append({"열 이름": col, "값": int(value), "개수": int(n)})
out_of_range = pd.DataFrame(rows)
if out_of_range.empty:
    print("범위를 벗어난 값이 없습니다.")
else:
    print(out_of_range.to_string(index=False))

# 9. 예상과 비교
title("9. 예상 확인")
edu_mar_bad = out_of_range[out_of_range["열 이름"].isin(["EDUCATION", "MARRIAGE"])] if not out_of_range.empty else out_of_range
p1 = total_missing < 100
p2 = age_min >= 20 and age_max <= 60
p3 = not edu_mar_bad.empty
print(f"① 결측값 100개 미만: {'맞음' if p1 else '틀림'} (실제 {total_missing}개)")
print(f"② 나이 20~60세: {'맞음' if p2 else '틀림'} (실제 {age_min}~{age_max}세)")
print(f"③ EDUCATION·MARRIAGE 에 이상한 값 있음: {'맞음' if p3 else '틀림'} "
      f"(범위 밖 {int(edu_mar_bad['개수'].sum()) if p3 else 0}건)")
