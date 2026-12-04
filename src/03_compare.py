# 03_compare.py
# 전통시장을 k=3 개 그룹으로 나누는 여러 방법을 비교하는 코드입니다.
#   실험 1: 스케일링(숫자 크기 맞추기)을 하기 전과 후의 K-Means 비교
#   실험 2: 같은 전처리에서 알고리즘 3가지 비교
# 점수는 실루엣 점수(-1 ~ 1, 클수록 그룹이 잘 나뉨)로 비교합니다.

import importlib.util
import os

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_PATH = "data/processed/markets_features.csv"
SCORE_PATH = "results/scoreboard.csv"
FIG_PATH = "results/figures/03_scoreboard.png"
K = 3
SEED = 42

# 01_preprocess.py 는 이름이 숫자로 시작해서 "import 01_preprocess" 로는 못 불러옵니다.
# 그래서 importlib 로 파일 경로를 직접 지정해서 불러옵니다.
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("preprocess", os.path.join(_here, "01_preprocess.py"))
preprocess = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preprocess)
make_pipeline_steps = preprocess.make_pipeline_steps

# 데이터 읽기: 시장명, 시도는 해석용이라 빼고 군집용 14개 열만 사용
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["시장명", "시도"])
print(f"군집에 쓰는 데이터: {X.shape[0]}행 × {X.shape[1]}열\n")


def impute_only():
    """(가)용 전처리: 점포수 빈 값만 중앙값으로 채우고, 다른 건 아무것도 안 함."""
    return ColumnTransformer(
        [("점포수빈값", SimpleImputer(strategy="median"), ["점포수"])],
        remainder="passthrough",
    )


def run(name, scaling, algo_name, prep, model):
    """전처리 → 군집 → 실루엣 점수 계산 → 결과 출력, 그리고 scoreboard 한 줄을 돌려줌."""
    data = prep.fit_transform(X)        # 이 실험이 실제로 군집에 넣은 데이터
    labels = model.fit_predict(data)    # 각 시장이 몇 번 그룹인지
    score = silhouette_score(data, labels)  # 같은 데이터 기준으로 점수 계산

    sizes = pd.Series(labels).value_counts().sort_index()
    # 점포수 평균은 해석하기 쉽게 원래 점포수(빈 값 제외)로 계산
    store_mean = df.groupby(labels)["점포수"].mean()

    print(f"===== {name} | {scaling} | {algo_name} =====")
    print(f"실루엣 점수: {score:.4f}")
    print(pd.DataFrame({"시장 수": sizes, "점포수 평균": store_mean.round(1)}).rename_axis("그룹").to_string())
    print()

    return {
        "실험": name,
        "스케일링": scaling,
        "알고리즘": algo_name,
        "k": K,
        "실루엣": round(score, 4),
        "그룹별 시장 수": " / ".join(f"{g}:{n}" for g, n in sizes.items()),
    }


rows = []

# [실험 1] 스케일링 전후 비교 - K-Means
rows.append(run("실험1-가", "없음(빈 값만 채움)", "K-Means",
                impute_only(), KMeans(n_clusters=K, random_state=SEED)))
rows.append(run("실험1-나", "Pipeline(log1p+StandardScaler)", "K-Means",
                make_pipeline_steps(), KMeans(n_clusters=K, random_state=SEED)))

# [실험 2] 알고리즘 비교 - 모두 (나)와 같은 전처리
rows.append(run("실험2-KMeans", "Pipeline(log1p+StandardScaler)", "K-Means",
                make_pipeline_steps(), KMeans(n_clusters=K, random_state=SEED)))
# 계층 군집은 무작위 요소가 없어서 random_state 가 없습니다.
rows.append(run("실험2-계층", "Pipeline(log1p+StandardScaler)", "Agglomerative(ward)",
                make_pipeline_steps(), AgglomerativeClustering(n_clusters=K, linkage="ward")))
rows.append(run("실험2-GMM", "Pipeline(log1p+StandardScaler)", "GaussianMixture",
                make_pipeline_steps(), GaussianMixture(n_components=K, random_state=SEED)))

# scoreboard 저장: 다시 실행해도 같은 실험이 두 줄로 쌓이지 않게,
# 예전 기록 중 이번에 돌린 실험 이름과 같은 줄은 지우고 새 결과로 바꿉니다.
new = pd.DataFrame(rows)
os.makedirs(os.path.dirname(SCORE_PATH), exist_ok=True)
if os.path.exists(SCORE_PATH):
    old = pd.read_csv(SCORE_PATH)
    old = old[~old["실험"].isin(new["실험"])]
    new = pd.concat([old, new], ignore_index=True)
new.to_csv(SCORE_PATH, index=False, encoding="utf-8-sig")
print(f"저장: {SCORE_PATH}")
print(new.to_string(index=False))

# 실루엣 점수 막대그래프 (가로 막대, 위에서부터 실험 순서대로)
plot = pd.DataFrame(rows).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(plot["실험"] + " (" + plot["알고리즘"] + ")", plot["실루엣"], color="#257de0", height=0.6)
ax.bar_label(bars, fmt="%.3f", padding=3, color="#191919", fontsize=9)
ax.set_title(f"실루엣 점수 비교 (k={K}, 클수록 그룹이 잘 나뉨)", loc="left")
ax.set_xlabel("실루엣 점수")
ax.set_xlim(0, max(plot["실루엣"]) * 1.15)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.tick_params(colors="#666666")
ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
fig.savefig(FIG_PATH, dpi=150)
plt.close(fig)
print(f"\n저장: {FIG_PATH}")
