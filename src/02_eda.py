# 02_eda.py
# 전처리한 데이터(markets_features.csv)를 그래프로 살펴보는 코드입니다.

import os

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 맥에서 한글이 깨지지 않게 AppleGothic 폰트 사용, 마이너스(-) 기호 깨짐 방지
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

DATA_PATH = "data/processed/markets_features.csv"
FIG_DIR = "results/figures"
BAR_COLOR = "#257de0"   # 막대·히스토그램 색 (파란색 한 가지)
TEXT_GRAY = "#666666"   # 축 글자 색

os.makedirs(FIG_DIR, exist_ok=True)
df = pd.read_csv(DATA_PATH)


def tidy(ax):
    """그래프를 깔끔하게: 위·오른쪽 테두리 없애고 격자는 연하게."""
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_GRAY)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


# (1) 품목별 취급 시장 수 막대그래프 (많은 순)
item_cols = [c for c in df.columns if c.startswith("품목_")]
counts = df[item_cols].sum().sort_values()  # 가로 막대는 아래부터 그려지므로 오름차순
counts.index = counts.index.str.replace("품목_", "")

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(counts.index, counts.values, color=BAR_COLOR, height=0.7)
ax.bar_label(bars, padding=3, color="#191919", fontsize=9)  # 막대 끝에 숫자 표시
ax.set_title(f"품목별 취급 시장 수 (전체 {len(df)}개 시장)", loc="left")
ax.set_xlabel("시장 수")
tidy(ax)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/01_item_counts.png", dpi=150)
plt.close(fig)

# (2) 점포수 분포: 로그 변환 전과 후를 나란히
stores = df["점포수"].dropna()  # 그래프에서는 빈 값 5개만 빼고 그림

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(stores, bins=40, color=BAR_COLOR, edgecolor="white")
axes[0].set_title("로그 변환 전", loc="left")
axes[0].set_xlabel("점포수")
axes[0].set_ylabel("시장 수")

axes[1].hist(np.log1p(stores), bins=40, color=BAR_COLOR, edgecolor="white")
axes[1].set_title("로그 변환 후 (log1p)", loc="left")
axes[1].set_xlabel("log(1 + 점포수)")
axes[1].set_ylabel("시장 수")

for ax in axes:
    tidy(ax)
fig.suptitle(f"점포수 분포 (빈 값 {df['점포수'].isna().sum()}개 제외)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/02_store_count_hist.png", dpi=150)
plt.close(fig)

print(f"저장: {FIG_DIR}/01_item_counts.png")
print(f"저장: {FIG_DIR}/02_store_count_hist.png")
