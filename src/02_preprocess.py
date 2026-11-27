# 02_preprocess.py
# 목적: 모델에 넣기 전에 데이터를 다듬는 "전처리기"를 만드는 함수를 정의합니다.
#       기준값(평균, 표준편차, 범주 목록)은 반드시 Train 에서만 배웁니다.

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
TARGET = "default"

# 숫자 크기에 의미가 없는 "종류" 열 → 원-핫 인코딩
CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]


def make_preprocessor(feature_cols):
    """
    전처리기를 만들어 돌려주는 함수입니다.
    - SEX, EDUCATION, MARRIAGE: 원-핫 인코딩 (예: EDUCATION=2 → [0,1,0,0])
    - 나머지 숫자 열: StandardScaler (평균 0, 표준편차 1로 크기를 맞춤)
    feature_cols: 정답 열을 뺀 입력 열 이름 목록
    """
    numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    return ColumnTransformer(
        transformers=[
            # handle_unknown="ignore": Train 에 없던 값이 나와도 오류 없이 모두 0 으로 처리
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", StandardScaler(), numeric_cols),
        ]
    )


if __name__ == "__main__":
    # 확인용: train 으로만 배우고(fit), train 과 valid 를 바꿔(transform) 봅니다.
    # test.csv 는 읽지 않습니다.
    train = pd.read_csv(DATA_DIR / "train.csv")
    valid = pd.read_csv(DATA_DIR / "valid.csv")

    X_train = train.drop(columns=[TARGET])
    X_valid = valid.drop(columns=[TARGET])

    preprocessor = make_preprocessor(X_train.columns.tolist())
    preprocessor.fit(X_train)  # 기준값은 Train 에서만!

    X_train_t = preprocessor.transform(X_train)
    X_valid_t = preprocessor.transform(X_valid)

    print(f"Train: 변환 전 {X_train.shape} → 변환 후 {X_train_t.shape}")
    print(f"Valid: 변환 전 {X_valid.shape} → 변환 후 {X_valid_t.shape}")
