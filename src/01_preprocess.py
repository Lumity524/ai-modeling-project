# 01_preprocess.py
# 원본 전통시장 데이터에서 "군집에 쓸 열"을 만들어 저장하는 코드입니다.
# 원본 파일(data/raw/markets.csv)은 읽기만 하고 절대 고치지 않습니다.

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RAW_PATH = "data/raw/markets.csv"
OUT_PATH = "data/processed/markets_features.csv"
BASE_YEAR = 2025  # 시장나이를 계산할 기준 연도


def make_pipeline_steps():
    """군집 전에 쓸 전처리 Pipeline 을 만들어 돌려줍니다.

    - 점포수: 빈 값을 중앙값으로 채운 뒤 log1p(=log(1+x)) 로 바꿉니다.
      점포가 아주 많은 시장 몇 곳 때문에 값이 한쪽으로 치우쳐 있어서,
      로그를 씌우면 큰 값과 작은 값의 차이가 줄어듭니다.
    - 나머지 열: 그대로 둡니다 (passthrough).
    - 마지막: 모든 열을 StandardScaler 로 평균 0, 표준편차 1 로 맞춥니다.
      이렇게 해야 숫자 크기가 큰 열(예: 시장나이)이 거리 계산을 독차지하지 않습니다.
    """
    store_steps = Pipeline([
        ("빈값채우기", SimpleImputer(strategy="median")),
        ("로그변환", FunctionTransformer(np.log1p)),
    ])
    column_steps = ColumnTransformer(
        [("점포수처리", store_steps, ["점포수"])],
        remainder="passthrough",  # 점포수 말고 나머지 열은 손대지 않음
    )
    return Pipeline([
        ("열별처리", column_steps),
        ("스케일링", StandardScaler()),
    ])


def main():
    # 1) 원본 읽기 (한글 CSV 라서 cp949)
    raw = pd.read_csv(RAW_PATH, encoding="cp949")

    # 2) 시장유형과 시장개설주기가 같은 정보인지 교차표로 확인
    #    (한 칸에만 숫자가 몰려 있으면 두 열은 사실상 같은 내용입니다)
    print("===== 시장유형 × 시장개설주기 교차표 =====")
    print(pd.crosstab(raw["시장유형"], raw["시장개설주기"]).to_string())
    print("→ 군집에는 시장유형만 사용합니다.\n")

    # 3) 결과 해석용 열: 시장명, 시도(도로명주소의 첫 단어)
    out = pd.DataFrame()
    out["시장명"] = raw["시장명"]
    out["시도"] = raw["소재지도로명주소"].str.split().str[0]

    # 4) 군집용 열 만들기
    # 점포수: 숫자로만 바꿔 둡니다. 빈 값은 그대로 (나중에 Pipeline 에서 채움)
    out["점포수"] = pd.to_numeric(raw["점포수"], errors="coerce")
    # 시장나이: 기준 연도 - 개설연도
    out["시장나이"] = BASE_YEAR - raw["개설연도"]
    # 상설여부: 시장유형이 정확히 '상설장'이면 1, 아니면 0
    out["상설여부"] = (raw["시장유형"] == "상설장").astype(int)
    # 화장실, 주차장: Y → 1, N → 0
    out["화장실"] = (raw["공중화장실보유여부"] == "Y").astype(int)
    out["주차장"] = (raw["주차장보유여부"] == "Y").astype(int)
    # 취급품목: '+' 로 쪼개서 품목마다 한 칸, 있으면 1 없으면 0
    items = raw["취급품목"].str.get_dummies(sep="+").add_prefix("품목_")
    out = pd.concat([out, items], axis=1)

    feature_cols = [c for c in out.columns if c not in ["시장명", "시도"]]
    print(f"군집용 열 {len(feature_cols)}개: {feature_cols}\n")

    # 5) 저장
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"저장: {OUT_PATH} ({out.shape[0]}행 × {out.shape[1]}열)\n")

    # 6) 요약 출력
    item_cols = [c for c in out.columns if c.startswith("품목_")]
    print(f"시장 하나당 평균 품목 수: {out[item_cols].sum(axis=1).mean():.2f}개\n")
    print("===== 군집용 열 요약 =====")
    print(out[feature_cols].describe().T.round(2).to_string())
    print(f"\n시도 빈 값: {out['시도'].isna().sum()}개 (도로명주소가 비어 있는 시장)")

    # 7) 전처리 Pipeline 확인용 실행 (모양만 출력)
    pipe = make_pipeline_steps()
    transformed = pipe.fit_transform(out[feature_cols])
    print(f"\nPipeline 변환 후 모양: {transformed.shape}")


if __name__ == "__main__":
    main()
