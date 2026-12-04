# 00_check_data.py
# 전통시장 원본 데이터를 "확인만" 하는 코드입니다.
# 데이터를 나누거나, 고치거나, 저장하지 않습니다.

import pandas as pd

# 원본 파일 위치
DATA_PATH = "data/raw/markets.csv"

# 1) 파일 읽기: utf-8 로 먼저 읽어 보고, 글자가 깨져서 실패하면 cp949 로 다시 읽습니다.
#    cp949 는 윈도우에서 한글을 저장할 때 자주 쓰는 방식입니다.
try:
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    used_encoding = "utf-8"
except UnicodeDecodeError:
    df = pd.read_csv(DATA_PATH, encoding="cp949")
    used_encoding = "cp949"

print(f"읽은 인코딩: {used_encoding}")

# 1. 행·열 개수, 열 이름과 자료형
print("\n===== 1. 행·열 개수, 열 이름과 자료형 =====")
print(f"행 개수: {df.shape[0]}, 열 개수: {df.shape[1]}")
print(df.dtypes.to_string())

# 2. 열별 빈 값 개수 (값이 비어 있는 칸이 몇 개인지)
print("\n===== 2. 열별 빈 값 개수 =====")
print(df.isna().sum().to_string())

# 3. 시장명 + 소재지도로명주소 가 똑같은 행이 몇 개인지 (첫 번째는 빼고 반복된 것만 셉니다)
print("\n===== 3. 시장명+소재지도로명주소 기준 중복 행 개수 =====")
dup_count = df.duplicated(subset=["시장명", "소재지도로명주소"]).sum()
print(f"중복 행 개수: {dup_count}")

# 4. 범주형 열의 값별 개수 (빈 값도 함께 셉니다)
print("\n===== 4. 범주형 열의 값별 개수 =====")
category_cols = ["시장유형", "시장개설주기", "사용가능상품권", "공중화장실보유여부", "주차장보유여부"]
for col in category_cols:
    print(f"\n[{col}]")
    print(df[col].value_counts(dropna=False).to_string())

# 5. 숫자 열의 최솟값·최댓값·평균
print("\n===== 5. 점포수, 개설연도 의 최솟값·최댓값·평균 =====")
for col in ["점포수", "개설연도"]:
    # 숫자가 아닌 값이 섞여 있을 수 있어서, 계산할 때만 숫자로 바꿔 봅니다 (원본 df 는 그대로)
    values = pd.to_numeric(df[col], errors="coerce")
    print(f"{col}: 최솟값 {values.min()}, 최댓값 {values.max()}, 평균 {values.mean():.2f}")

# 6. 취급품목을 '+' 로 쪼갠 뒤, 품목 이름별로 몇 번 나오는지 (많은 순)
print("\n===== 6. 취급품목 품목 이름별 개수 (많은 순) =====")
items = df["취급품목"].dropna().str.split("+").explode().str.strip()
print(items.value_counts().to_string())
