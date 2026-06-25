"""
CUPED 분산 감소 (Controlled-experiment Using Pre-Experiment Data)
====================================================
아이디어
  실험 전 공변량 X(=pre_purchases)가 결과 Y와 상관이 있으면,
  그 상관만큼 Y의 분산을 깎아 같은 표본으로 더 정밀하게 추정한다.

      Y_cuped = Y - theta * (X - mean(X)),   theta = Cov(Y, X) / Var(X)

  - 평균(=처치효과 추정)은 보존: E[X - mean(X)] = 0
  - 분산은 (1 - rho^2)배로 감소  (rho = corr(X, Y))

핵심 전제
  X 는 반드시 '실험 전' 데이터여야 한다. 처치 후 변수(clicked 등)를
  쓰면 처치효과 자체를 깎아 ATE가 편향된다. (아래 [4]에서 시연)

두 지표 대비
  - 전환(binary, 희박): 상관 상한이 낮아 CUPED 이득이 작다
  - 유저당 매출(연속, 고분산): 상관이 높아 CUPED가 빛난다
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("ab_push_experiment.csv")


def cuped_transform(Y, X):
    """theta를 전체 풀에서 추정해 CUPED 보정값 반환."""
    X = X.astype(float)
    theta = np.cov(Y, X, bias=True)[0, 1] / X.var()
    return Y - theta * (X - X.mean()), theta


def compare(df, ycol, label, scale=1.0, unit=""):
    """원지표 vs CUPED 보정지표의 ATE·SE·CI·p·검정력 비교."""
    Y = df[ycol].to_numpy(float)
    X = df["pre_purchases"].to_numpy(float)
    Yc, theta = cuped_transform(Y, X)

    g = df.assign(_Y=Y, _Yc=Yc).groupby("group", observed=True)
    cY, tY = g.get_group("control")._Y, g.get_group("treatment")._Y
    cC, tC = g.get_group("control")._Yc, g.get_group("treatment")._Yc

    def stat(c, t):
        ate = t.mean() - c.mean()
        se = np.sqrt(t.var(ddof=1)/len(t) + c.var(ddof=1)/len(c))
        _, p = stats.ttest_ind(t, c, equal_var=False)
        return ate, se, p

    a0, se0, p0 = stat(cY, tY)
    a1, se1, p1 = stat(cC, tC)
    vr = 1 - Yc.var() / Y.var()          # 실측 분산감소
    rho = np.corrcoef(X, Y)[0, 1]

    s = scale
    print(f"\n[{label}]  theta={theta:.4f}  rho={rho:.3f}")
    print(f"  {'':10}{'ATE':>12}{'SE':>12}{'95% CI':>26}{'p':>10}")
    print(f"  {'원지표':8}{a0*s:>12.3f}{se0*s:>12.3f}"
          f"{f'[{(a0-1.96*se0)*s:.3f}, {(a0+1.96*se0)*s:.3f}]':>26}{p0:>10.2g}  {unit}")
    print(f"  {'CUPED':8}{a1*s:>12.3f}{se1*s:>12.3f}"
          f"{f'[{(a1-1.96*se1)*s:.3f}, {(a1+1.96*se1)*s:.3f}]':>26}{p1:>10.2g}  {unit}")
    print(f"  -> 분산감소 {vr*100:.1f}% (이론 rho^2={rho**2*100:.1f}%), "
          f"SE {(1-se1/se0)*100:.1f}% 축소, 동일 검정력에 표본 ~{vr*100:.0f}% 절감")
    return dict(label=label, se0=se0*s, se1=se1*s, vr=vr)


print("=" * 64)
print("CUPED 분산 감소 — 사전 공변량: pre_purchases (실험 전 90일 구매횟수)")
print("=" * 64)

# 균형 확인: 사전 공변량이 그룹 간 균형이어야 ATE 불편
xb = df.groupby("group", observed=True).pre_purchases.mean()
print(f"\n[사전 공변량 균형] control={xb['control']:.3f}  treatment={xb['treatment']:.3f}"
      f"  (랜덤배정이면 균형 → ATE 보존)")

# [1] 전환율 (binary, %p 스케일)
r_conv = compare(df, "purchased", "전환율 (binary)", scale=100, unit="%p")

# [2] 유저당 매출 (연속, 원)
r_rev = compare(df, "spend", "유저당 매출 (연속)", scale=1.0, unit="KRW")

# ---------------------------------------------------------------
# [3] 매출 지표 SE 비교 그림
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4))
labels = ["Conversion\n(binary)", "Revenue/user\n(continuous)"]
se0 = [r_conv["se0"], r_rev["se0"]]
se1 = [r_conv["se1"], r_rev["se1"]]
# 각 지표 SE를 자기 원지표=100으로 정규화해 축소폭만 비교
norm0 = [1.0, 1.0]
norm1 = [r_conv["se1"]/r_conv["se0"], r_rev["se1"]/r_rev["se0"]]
x = np.arange(len(labels))
ax.bar(x - 0.2, norm0, 0.4, label="Original", color="#adb5bd")
ax.bar(x + 0.2, norm1, 0.4, label="CUPED", color="#d9480f")
for xi, v in zip(x + 0.2, norm1):
    ax.text(xi, v + 0.025, f"-{(1-v)*100:.0f}%", ha="center", fontsize=9, color="#333")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Standard error (original = 1.0)")
ax.set_title("CUPED: standard error reduction by metric")
ax.legend(); ax.set_ylim(0, 1.15)
fig.tight_layout(); fig.savefig("cuped.png", dpi=120)
print("\n  그림 저장: cuped.png")

# ---------------------------------------------------------------
# [4] 경고 시연: 처치 후 변수(clicked)를 공변량으로 쓰면 ATE 편향
# ---------------------------------------------------------------
print("\n[경고] 처치 후 변수(clicked)를 공변량으로 오용하면?")
Y = df.purchased.to_numpy(float)
Xpost = df.clicked.to_numpy(float)
theta_bad = np.cov(Y, Xpost, bias=True)[0, 1] / Xpost.var()
Ybad = Y - theta_bad * (Xpost - Xpost.mean())
g = df.assign(_Yb=Ybad).groupby("group", observed=True)._Yb
ate_true = df.groupby("group", observed=True).purchased.mean().diff().iloc[-1]
ate_bad = g.mean().diff().iloc[-1]
print(f"  올바른 ATE(원지표)        = {ate_true*100:+.3f}%p")
print(f"  clicked로 '보정'한 ATE    = {ate_bad*100:+.3f}%p  <- 처치효과가 깎여 편향")
print("  교훈: 공변량은 처치에 영향받지 않은 '실험 전' 데이터여야 한다.")
