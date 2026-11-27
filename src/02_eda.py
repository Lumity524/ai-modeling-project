# 02_eda.py
# 목적: Train 데이터만 보고 그래프 2개를 그려 저장합니다. (Valid/Test 는 보지 않습니다)

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장하는 방식
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "train.csv"
FIG_DIR = PROJECT_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)  # 폴더가 없으면 만듭니다.

# 맥 한글 폰트 설정 + 마이너스(-) 기호가 네모로 깨지는 것 방지
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

train = pd.read_csv(TRAIN_PATH)

# (1) default 0/1 비율 막대그래프
ratio = train["default"].value_counts(normalize=True).sort_index() * 100
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["0 (정상)", "1 (연체)"], ratio.values, color=["#4C78A8", "#E45756"])
ax.bar_label(bars, fmt="%.1f%%")  # 막대 위에 숫자 표시
ax.set_title("다음 달 연체 여부 비율 (Train)")
ax.set_ylabel("비율 (%)")
ax.set_ylim(0, 100)
fig.tight_layout()
fig.savefig(FIG_DIR / "01_default_ratio.png", dpi=150)
plt.close(fig)

# (2) PAY_0(9월 상환 상태) 값별 연체율 막대그래프
#     같은 PAY_0 값을 가진 사람들 중 몇 %가 연체했는지 계산합니다.
rate = train.groupby("PAY_0")["default"].mean().sort_index() * 100
count = train["PAY_0"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(rate.index.astype(str), rate.values, color="#E45756")
ax.bar_label(bars, labels=[f"{r:.0f}%\n(n={count[k]})" for k, r in rate.items()], fontsize=8)
ax.axhline(train["default"].mean() * 100, color="gray", linestyle="--", label="전체 평균 연체율")
ax.set_title("9월 상환 상태(PAY_0)별 연체율 (Train)")
ax.set_xlabel("PAY_0 (-2·-1·0: 제때 냄 계열, 1 이상: 그 개월 수만큼 밀림)")
ax.set_ylabel("연체율 (%)")
ax.set_ylim(0, 110)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "02_pay0_default_rate.png", dpi=150)
plt.close(fig)

print("저장 완료:")
for p in sorted(FIG_DIR.glob("*.png")):
    print(" -", p.relative_to(PROJECT_DIR))
