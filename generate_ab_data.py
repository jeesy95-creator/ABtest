"""
A/B Test 시뮬레이션 데이터 생성기 (DGP)
====================================================
시나리오: 구단 앱 티켓 재구매 푸시 알림
  - control   : 일반 문구 푸시
  - treatment : 개인화 문구 푸시 (응원팀·선호 좌석 기반)

핵심 설계
  - 실험 단위: 사용자(user-level)
  - OEC: 발송 -> 7일 내 티켓 구매 전환율 (binary)
  - 효과의 동인: '선호 명확도(clarity)' (등급은 프록시)
  - 처치 효과는 로그오즈 스케일에서 clarity에 비례:
        logit(p_treat) = logit(p_control) + tau_max * clarity * novelty(t)
    -> 헤비는 상대효과 크지만 baseline 포화로 절대 lift는 눌림
    -> 라이트가 절대 lift에서 치고 올라옴
  - 의도적으로 심은 함정: novelty effect, SRM, guardrail 트레이드오프
"""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy import stats

# =====================================================================
# 1. 파라미터 (합의된 기본값)
# =====================================================================
SEED = 42
N_USERS = 30_000
EXPERIMENT_DAYS = 28

# 등급 분포
GRADES = ["new", "light", "heavy"]
GRADE_PROB = np.array([0.40, 0.40, 0.20])

# 등급별 선호 명확도 clarity ~ Beta(a, b)
CLARITY_BETA = {
    "new":   (2, 8),   # 평균 ~0.20
    "light": (5, 5),   # 평균 ~0.50
    "heavy": (8, 2),   # 평균 ~0.80
}

# 등급별 control(일반 푸시) 7일 전환율 baseline
BASE_RATE = {
    "new":   0.020,
    "light": 0.030,
    "heavy": 0.045,
}

# 잠재 구매성향 u (실험 전/후 구매를 공통으로 구동) — CUPED용 사전 공변량의 원천
GRADE_MEAN_U = {"new": -0.5, "light": 0.0, "heavy": 0.7}
U_SD = 0.8
BETA_PROP = 1.2      # baseline 전환율에 성향(등급 내 변동)이 미치는 영향
PRE_INTERCEPT = 0.0  # 실험 전 90일 구매횟수 ~ Poisson(exp(PRE_INTERCEPT + PRE_SLOPE*u))
PRE_SLOPE = 1.0

# 처치 효과 (로그오즈). clarity=1, novelty=1 기준 최대 효과
TAU_MAX = 0.40

# novelty: 할당 시점 t(일)에 따른 효과 배수. 첫날 2.0 -> 감쇠 -> ~1.0
def novelty_mult(t):
    return 1.0 + 1.0 * np.exp(-t / 10.0)

# 퍼널: 발송 대비 클릭률 (구매율보다 항상 높아야 함)
CLICK_RATE_BASE = 0.060          # control 클릭률
CLICK_LIFT_TREAT = 0.30          # 개인화의 클릭률 상대 lift

# guardrail: 알림 차단(opt-out)
OPTOUT_BASE = 0.015              # control opt-out
OPTOUT_TREAT_ADD = 0.003         # 개인화의 추가 opt-out (+0.3%p)

# 객단가(구매 시, KRW). 등급별 lognormal median
SPEND_MEDIAN = {"new": 40_000, "light": 60_000, "heavy": 90_000}
SPEND_SIGMA = 0.45

# 배정: 50:50 의도하되 SRM 시연용으로 미세하게 틀기
ASSIGN_P_TREAT = 0.513

rng = np.random.default_rng(SEED)

# =====================================================================
# 2. 유저 생성
# =====================================================================
grade = rng.choice(GRADES, size=N_USERS, p=GRADE_PROB)

clarity = np.empty(N_USERS)
for g, (a, b) in CLARITY_BETA.items():
    mask = grade == g
    clarity[mask] = rng.beta(a, b, size=mask.sum())

base_rate = np.array([BASE_RATE[g] for g in grade])

# 잠재 구매성향 u: 등급별 평균 + 개인 변동. 실험 전/후 구매를 공통으로 구동
grade_mean_u = np.array([GRADE_MEAN_U[g] for g in grade])
u = rng.normal(grade_mean_u, U_SD)
u_centered = u - grade_mean_u                       # 등급 내 변동분 (등급 평균효과는 BASE_RATE가 담당)

# 실험 전 90일 구매횟수 (관측 가능한 사전 공변량)
pre_purchases = rng.poisson(np.exp(PRE_INTERCEPT + PRE_SLOPE * u))

# 할당 시점 (0~27일 균등)
assign_day = rng.integers(0, EXPERIMENT_DAYS, size=N_USERS)

# =====================================================================
# 3. 실험군 배정 (SRM 반영)
# =====================================================================
group = np.where(
    rng.random(N_USERS) < ASSIGN_P_TREAT, "treatment", "control"
)
is_treat = group == "treatment"

# =====================================================================
# 4. 전환 확률 (OEC) 계산
# =====================================================================
logit_base = logit(base_rate) + BETA_PROP * u_centered
effect = TAU_MAX * clarity * novelty_mult(assign_day)   # 로그오즈 가산항
logit_p = logit_base + np.where(is_treat, effect, 0.0)
p_purchase = expit(logit_p)

purchased = rng.random(N_USERS) < p_purchase

# =====================================================================
# 5. 퍼널: 클릭 (구매자는 반드시 클릭 -> click >= purchase 일관성 보장)
# =====================================================================
p_click_total = CLICK_RATE_BASE * np.where(is_treat, 1 + CLICK_LIFT_TREAT, 1.0)
# 전체 클릭률을 맞추되 구매분을 제외한 잔여를 비구매자에 배분
p_click_resid = np.clip(
    (p_click_total - p_purchase) / np.clip(1 - p_purchase, 1e-9, None), 0, 1
)
clicked = purchased | (rng.random(N_USERS) < p_click_resid)

# =====================================================================
# 6. guardrail(opt-out)과 객단가
# =====================================================================
p_optout = OPTOUT_BASE + np.where(is_treat, OPTOUT_TREAT_ADD, 0.0)
opted_out = rng.random(N_USERS) < p_optout

spend = np.zeros(N_USERS)
buy_idx = np.where(purchased)[0]
medians = np.array([SPEND_MEDIAN[g] for g in grade[buy_idx]])
mu_spend = np.log(medians) + 0.6 * u_centered[buy_idx]   # 성향 높을수록 객단가↑
spend[buy_idx] = rng.lognormal(mu_spend, SPEND_SIGMA)

# =====================================================================
# 7. 데이터프레임
# =====================================================================
df = pd.DataFrame({
    "user_id": np.arange(N_USERS),
    "grade": grade,
    "clarity": clarity.round(4),
    "pre_purchases": pre_purchases,
    "group": group,
    "assign_day": assign_day,
    "clicked": clicked.astype(int),
    "purchased": purchased.astype(int),
    "spend": spend.round(0).astype(int),
    "opted_out": opted_out.astype(int),
})

# =====================================================================
# 8. 검증 (생성된 데이터가 의도한 DGP를 담았는지)
# =====================================================================
def pct(x):
    return f"{100*x:.2f}%"

print("=" * 64)
print("데이터 생성 검증")
print("=" * 64)
print(f"총 사용자: {len(df):,}")

# --- (a) SRM 점검: 50:50 기대 대비 카이제곱 ---
n_c = (df.group == "control").sum()
n_t = (df.group == "treatment").sum()
chi2, p_srm = stats.chisquare([n_c, n_t], [N_USERS/2, N_USERS/2])
print("\n[배정 / SRM]")
print(f"  control={n_c:,}  treatment={n_t:,}  비율={n_t/len(df):.4f}")
print(f"  SRM 카이제곱 p={p_srm:.4f}  -> {'⚠ SRM 의심(의도된 함정)' if p_srm < 0.01 else '정상'}")

# --- (b) 전체 OEC: 그룹별 전환율, 상대/절대 lift ---
cr = df.groupby("group", observed=True).purchased.mean()
abs_lift = cr["treatment"] - cr["control"]
rel_lift = abs_lift / cr["control"]
print("\n[전체 OEC]")
print(f"  control   전환율 = {pct(cr['control'])}")
print(f"  treatment 전환율 = {pct(cr['treatment'])}")
print(f"  절대 lift = +{pct(abs_lift)} / 상대 lift = +{rel_lift*100:.1f}%")

# --- (c) 핵심: 등급별 상대 vs 절대 lift 괴리 ---
print("\n[등급별 효과 — 상대 vs 절대 괴리 확인]")
print(f"  {'grade':6} {'control':>8} {'treat':>8} {'절대':>8} {'상대':>8}")
for g in GRADES:
    sub = df[df.grade == g]
    c = sub[sub.group == "control"].purchased.mean()
    t = sub[sub.group == "treatment"].purchased.mean()
    print(f"  {g:6} {pct(c):>8} {pct(t):>8} {('+'+pct(t-c)):>8} {('+'+format((t-c)/c*100,'.1f')+'%'):>8}")

# --- (d) novelty: 할당 주차별 treatment 상대 lift (초반 과대 확인) ---
print("\n[novelty — 할당 주차별 상대 lift]")
df["week"] = df.assign_day // 7
for w in sorted(df.week.unique()):
    sub = df[df.week == w]
    c = sub[sub.group == "control"].purchased.mean()
    t = sub[sub.group == "treatment"].purchased.mean()
    print(f"  week {w}: 상대 lift = +{(t-c)/c*100:.1f}%")

# --- (e) 퍼널 / guardrail ---
print("\n[퍼널 & guardrail]")
ck = df.groupby("group", observed=True).clicked.mean()
oo = df.groupby("group", observed=True).opted_out.mean()
print(f"  클릭률   control={pct(ck['control'])}  treatment={pct(ck['treatment'])}")
print(f"  opt-out  control={pct(oo['control'])}  treatment={pct(oo['treatment'])}")
print(f"  일관성 체크(구매>클릭인 행)={(df.purchased > df.clicked).sum()}건 (0이어야 정상)")

# --- (f) 객단가 ---
print("\n[객단가 (구매자, 등급별 중앙값)]")
buyers = df[df.purchased == 1]
for g in GRADES:
    med = buyers[buyers.grade == g].spend.median()
    print(f"  {g:6} 중앙값 ≈ {med:,.0f} KRW")

# --- (g) CUPED 적합성: 사전 공변량과 결과의 상관 ---
rho_conv = np.corrcoef(df.pre_purchases, df.purchased)[0, 1]
rho_rev = np.corrcoef(df.pre_purchases, df.spend)[0, 1]
print("\n[CUPED 적합성] corr(pre_purchases, ·)")
print(f"  전환(binary) rho={rho_conv:.3f}  기대 분산감소 ≈ {100*rho_conv**2:.1f}%")
print(f"  매출(연속)   rho={rho_rev:.3f}  기대 분산감소 ≈ {100*rho_rev**2:.1f}%")

# =====================================================================
# 9. 저장
# =====================================================================
out = df.drop(columns=["week"])
out.to_csv("ab_push_experiment.csv", index=False)
print("\n저장 완료: ab_push_experiment.csv")
