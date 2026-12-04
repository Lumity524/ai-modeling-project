# 04_k_and_profile.py
# 1) 그룹 수 k 를 2~8 로 바꿔 보며 몇 개로 나누는 게 좋은지 살펴봅니다.
# 2) k=3 으로 나눈 그룹마다 어떤 특징이 있는지(프로필) 정리합니다.
# 그룹 이름은 붙이지 않고, 숫자(그룹 0, 1, 2)로만 표시합니다.

import importlib.util
import os

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

RAW_PATH = "data/raw/markets.csv"
DATA_PATH = "data/processed/markets_features.csv"
OUT_PATH = "data/processed/markets_clusters.csv"
SCORE_PATH = "results/scoreboard.csv"
FIG_DIR = "results/figures"
SEED = 42
K_FINAL = 3
COLORS = ["#257de0", "#f47230", "#00b894"]  # 그룹 0, 1, 2 색 (색약도 구분되는 조합)

# 01_preprocess.py 의 make_pipeline_steps() 를 importlib 로 불러오기 (이름이 숫자로 시작해서)
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("preprocess", os.path.join(_here, "01_preprocess.py"))
preprocess = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preprocess)
make_pipeline_steps = preprocess.make_pipeline_steps

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["시장명", "시도"])
feature_cols = list(X.columns)
binary_cols = [c for c in feature_cols if c not in ["점포수", "시장나이"]]  # 0/1 로 된 열

# 전처리는 k 와 상관없이 같으므로 한 번만 해 둡니다.
prep = make_pipeline_steps()
Z = prep.fit_transform(X)  # 점포수 빈 값 채우기 → log1p → 전체 StandardScaler

# =========================================================
# [1. k 탐색]
# =========================================================
print("===== 1. k 탐색 (K-Means) =====")
results = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=SEED)
    labels = km.fit_predict(Z)
    sizes = pd.Series(labels).value_counts().sort_index()
    results.append({
        "k": k,
        "실루엣": silhouette_score(Z, labels),  # 클수록 그룹이 잘 나뉨
        "inertia": km.inertia_,                 # 그룹 안 거리 합, 작을수록 그룹이 촘촘함
        "그룹별 시장 수": " / ".join(f"{g}:{n}" for g, n in sizes.items()),
    })
k_table = pd.DataFrame(results)
print(k_table[["k", "실루엣", "inertia"]].round(4).to_string(index=False))

s2 = k_table.loc[k_table["k"] == 2, "실루엣"].item()
s3 = k_table.loc[k_table["k"] == 3, "실루엣"].item()
print(f"\nk=2 실루엣 {s2:.4f} - k=3 실루엣 {s3:.4f} = 차이 {s2 - s3:+.4f}")

# scoreboard 에 k 마다 한 줄씩 기록 (같은 실험 이름이 있으면 새 결과로 바꿈)
new = pd.DataFrame({
    "실험": [f"실험4-k{k}" for k in k_table["k"]],
    "스케일링": "Pipeline(log1p+StandardScaler)",
    "알고리즘": "K-Means",
    "k": k_table["k"],
    "실루엣": k_table["실루엣"].round(4),
    "그룹별 시장 수": k_table["그룹별 시장 수"],
})
if os.path.exists(SCORE_PATH):
    old = pd.read_csv(SCORE_PATH)
    new = pd.concat([old[~old["실험"].isin(new["실험"])], new], ignore_index=True)
new.to_csv(SCORE_PATH, index=False, encoding="utf-8-sig")
print(f"scoreboard 기록: {SCORE_PATH}")

# k 탐색 그래프: 실루엣과 inertia 는 단위가 달라서 그래프 두 개로 나란히 그림
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col, title in [(axes[0], "실루엣", "실루엣 점수 (클수록 좋음)"),
                       (axes[1], "inertia", "inertia (그룹 안 거리 합, 작을수록 촘촘)")]:
    ax.plot(k_table["k"], k_table[col], color=COLORS[0], linewidth=2, marker="o", markersize=7)
    # k=2, k=3 은 비교 대상이라 값을 적어 둠
    for k in [2, 3]:
        v = k_table.loc[k_table["k"] == k, col].item()
        ax.annotate(f"{v:.3f}" if col == "실루엣" else f"{v:,.0f}", (k, v),
                    textcoords="offset points", xytext=(8, 6), fontsize=9, color="#191919")
    ax.set_title(title, loc="left")
    ax.set_xlabel("그룹 수 k")
    ax.set_xticks(k_table["k"])
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/04_k_search.png", dpi=150)
plt.close(fig)
print(f"저장: {FIG_DIR}/04_k_search.png")

# =========================================================
# [2. 그룹 프로필 - k=3]
# =========================================================
print(f"\n===== 2. 그룹 프로필 (k={K_FINAL}) =====")
km = KMeans(n_clusters=K_FINAL, random_state=SEED)
df["그룹"] = km.fit_predict(Z)

# (1) 그룹별 시장 수
print("\n[그룹별 시장 수]")
print(df["그룹"].value_counts().sort_index().rename("시장 수").to_string())

# (2) 14개 열의 그룹별 평균: 점포수는 원래 단위(빈 값 제외), 시장나이는 년, 0/1 열은 %
means = df.groupby("그룹")[feature_cols].mean().T
means["전체"] = df[feature_cols].mean()
shown = means.copy()
shown.loc[binary_cols] = shown.loc[binary_cols] * 100
shown.index = [f"{c} (%)" if c in binary_cols else c for c in shown.index]
shown = shown.rename(index={"점포수": "점포수 (개)", "시장나이": "시장나이 (년)"})
shown.columns = [f"그룹 {c}" if c != "전체" else c for c in shown.columns]
print("\n[14개 열의 그룹별 평균]")
print(shown.round(1).to_string())

# (3) 전체 평균보다 많이 높거나 낮은 열 3개씩
#     단위가 다른 열끼리 비교하려고, 군집에 실제로 넣은 표준화 데이터(Z)의 그룹 평균을 씁니다.
#     전체 평균이 0 이므로, 이 값은 "전체보다 표준편차 몇 배만큼 높은가/낮은가"를 뜻합니다.
#     (점포수는 log1p 를 씌운 뒤의 값 기준입니다)
z_means = pd.DataFrame(Z, columns=feature_cols).groupby(df["그룹"]).mean()
print("\n[전체 평균과 가장 많이 다른 열 3개 (표준화 점수, +는 높음 / -는 낮음)]")
for g in z_means.index:
    top3 = z_means.loc[g].abs().sort_values(ascending=False).index[:3]
    parts = []
    for c in top3:
        z = z_means.loc[g, c]
        if c in binary_cols:
            detail = f"{means.loc[c, g] * 100:.0f}% vs 전체 {means.loc[c, '전체'] * 100:.0f}%"
        elif c == "점포수":
            detail = f"평균 {means.loc[c, g]:.0f}개 vs 전체 {means.loc[c, '전체']:.0f}개"
        else:
            detail = f"평균 {means.loc[c, g]:.0f}년 vs 전체 {means.loc[c, '전체']:.0f}년"
        parts.append(f"{c} {z:+.2f} ({detail})")
    print(f"그룹 {g}: " + " | ".join(parts))

# (4) 시도 채우기: 도로명주소가 없어 시도가 빈 시장은 원본의 지번주소 첫 단어로 채움
raw = pd.read_csv(RAW_PATH, encoding="cp949")
assert len(raw) == len(df) and (raw["시장명"] == df["시장명"]).all(), "원본과 행 순서가 다릅니다"
missing = df["시도"].isna()
df.loc[missing, "시도"] = raw.loc[missing, "소재지지번주소"].str.split().str[0]
print(f"\n시도 빈 값 {missing.sum()}개를 지번주소로 채움 → 남은 빈 값 {df['시도'].isna().sum()}개")

print("\n[그룹별 시도 상위 3개 (시장 수, 그룹 안 비율)]")
for g, sub in df.groupby("그룹"):
    top = sub["시도"].value_counts().head(3)
    print(f"그룹 {g}: " + ", ".join(f"{s} {n}개({n / len(sub) * 100:.0f}%)" for s, n in top.items()))

# (5) 대표 시장: 그룹 중심(평균 위치)에 가장 가까운 시장 5개
dist = km.transform(Z)  # 각 시장과 각 그룹 중심 사이의 거리
print("\n[그룹별 대표 시장 5개 (그룹 중심에 가까운 순)]")
for g in range(K_FINAL):
    idx = np.where(df["그룹"] == g)[0]
    nearest = idx[np.argsort(dist[idx, g])[:5]]
    names = [f"{df.loc[i, '시장명']}({df.loc[i, '시도']})" for i in nearest]
    print(f"그룹 {g}: " + ", ".join(names))

# (6) 저장: 시장명, 시도, 그룹 번호
df[["시장명", "시도", "그룹"]].to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print(f"\n저장: {OUT_PATH}")

# (7) 그룹별 평균 비교 그래프: 단위가 달라서 표준화 점수(전체 평균 = 0)로 그림
labels_y = [c.replace("품목_", "") for c in feature_cols][::-1]
y = np.arange(len(feature_cols))
h = 0.26
fig, ax = plt.subplots(figsize=(9, 9))
for i, g in enumerate(z_means.index):
    ax.barh(y + (1 - i) * h, z_means.loc[g, feature_cols[::-1]], height=h - 0.03,
            color=COLORS[i], label=f"그룹 {g} ({(df['그룹'] == g).sum()}개)")
ax.axvline(0, color="#191919", linewidth=1)
ax.set_yticks(y, labels_y)
ax.set_title(f"그룹별 평균 비교 (k={K_FINAL}, 0 = 전체 평균)", loc="left")
ax.set_xlabel("표준화 점수 (+: 전체보다 높음, -: 낮음 / 점포수는 log 기준)")
ax.legend(loc="upper left", frameon=False)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.tick_params(colors="#666666")
ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/04_profile.png", dpi=150)
plt.close(fig)
print(f"저장: {FIG_DIR}/04_profile.png")
