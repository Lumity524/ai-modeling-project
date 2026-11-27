# 01_split.py
# 목적: 원본 데이터를 정리한 뒤 Train / Valid / Test 로 "딱 한 번" 나눠서 저장합니다.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_DIR / "data" / "raw" / "default of credit card clients.xls"
DATA_DIR = PROJECT_DIR / "data"
RANDOM_STATE = 42  # 매번 같은 결과가 나오도록 고정한 숫자

# 1) 읽기: 첫 줄은 X1~X23 이라서 두 번째 줄(header=1)을 열 이름으로 씁니다.
df = pd.read_excel(RAW_PATH, header=1)

# 2) 정답 열 이름을 짧게 바꿉니다.
df = df.rename(columns={"default payment next month": "default"})

# 3) ID 는 고객 번호일 뿐 연체와 상관없으므로 지웁니다.
df = df.drop(columns=["ID"])

# 4) 설명서에 없는 값을 '기타'로 합칩니다.
#    EDUCATION: 0, 5, 6 → 4(기타) / MARRIAGE: 0 → 3(기타)
#    PAY 열의 -2, 0 과 BILL_AMT 음수는 의미가 있는 값일 수 있어 그대로 둡니다.
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

# 5) 나누기: 한 번에 60/20/20 을 못 나누므로 두 번에 걸쳐 나눕니다.
#    (1) 전체 → Train 60% + 나머지 40%
#    (2) 나머지 40% → Valid 20% + Test 20% (반반)
#    stratify 를 쓰면 세 세트의 연체 비율이 거의 같게 유지됩니다.
train, rest = train_test_split(
    df, test_size=0.4, stratify=df["default"], random_state=RANDOM_STATE
)
valid, test = train_test_split(
    rest, test_size=0.5, stratify=rest["default"], random_state=RANDOM_STATE
)

# 6) 저장
train.to_csv(DATA_DIR / "train.csv", index=False)
valid.to_csv(DATA_DIR / "valid.csv", index=False)
test.to_csv(DATA_DIR / "test.csv", index=False)

# 7) 확인 출력
print("세트별 행 수와 연체(default=1) 비율")
for name, part in [("Train", train), ("Valid", valid), ("Test", test)]:
    print(f"{name:5s}: {len(part):6d}행, 연체 비율 {part['default'].mean() * 100:.2f}%")
print(f"합계 : {len(train) + len(valid) + len(test):6d}행")
