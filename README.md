# 구단 앱 티켓 재구매 A/B 테스트 시뮬레이션

개인화 푸시 알림(응원팀·선호 좌석 기반)의 7일 내 티켓 재구매 전환율 향상 효과를 검증하는 A/B 테스트를 시뮬레이션합니다.

단순 데이터 생성이 아니라 실무에서 마주치는 함정(SRM, Novelty Effect, HTE 괴리)을 DGP에 의도적으로 심고, 분석을 통해 발견·해석·의사결정까지 이어지는 전체 파이프라인을 구현합니다.

---

## 파일 구성

| 파일 | 역할 |
|---|---|
| `generate_ab_data.py` | DGP — 30,000명 실험 데이터 생성 (SRM·novelty·HTE 함정 내장) |
| `cuped.py` | CUPED 구현 + post-treatment 변수 오용 경고 시연 |
| `ab_test_analysis.ipynb` | 전체 분석 파이프라인 (SRM → 검정력 → OEC+CUPED → Guardrail → Novelty → HTE → 의사결정) |
| `ab_push_experiment.csv` | 생성된 실험 데이터 (30,000 rows) |

---

## 분석 파이프라인 (`ab_test_analysis.ipynb`)

### Step 1 · SRM 검사
배정 목표 50:50 대비 실제 비율(51.3:48.7)을 카이제곱 검정으로 탐지.  
`p < 0.001` → **SRM 감지**, 배정 파이프라인 점검 필요 시뮬레이션.

### Step 2 · 사전 검정력 분석
MDE(최소 탐지 효과)별 필요 표본 크기 계산 및 실제 표본으로 달성 가능한 검정력 확인.

```
MDE +10% 기준: 필요 n/그룹 ≈ 28,000 → 실제 n ≈ 14,600 → 달성 검정력 약 67%
```

### Step 3 · OEC 분석 (원지표 + CUPED)
```
Y_cuped = Y - θ · (X - mean(X)),   θ = Cov(Y, X) / Var(X)
```
- 전환율 절대 lift **+1.55%p** (상대 +47.4%, p < 0.001)
- CUPED 적용 시 SE 4.5% 축소 → 동일 검정력에 표본 절감

### Step 4 · Guardrail 분석
| 지표 | ATE | 판단 |
|---|---|---|
| 전환율 (OEC) | +1.55%p | PASS |
| 유저당 매출 | +1,994 KRW | PASS |
| opt-out율 | +0.47%p | WARN — 장기 모니터링 |

전환 수익 vs 이탈 LTV 손실 트레이드오프 정량화.

### Step 5 · Novelty 효과 탐지
주차별 상대 lift를 추적해 Week 0의 과대 측정 여부 확인.  
초기 데이터에만 의존한 의사결정의 위험성 시뮬레이션.

### Step 6 · 세그먼트별 HTE

| 등급 | 유저당 절대 lift | 유저당 상대 lift | 총 전환 기여 |
|---|---|---|---|
| new | +0.52%p | +18.5% | 낮음 |
| light | +1.97%p | **+48.9%** | **최대** (모수 2×) |
| heavy | **+2.71%p** | +39.8% | 중간 |

핵심 인사이트: **유저당 lift는 heavy가 최대**, **총 전환 기여는 light가 최대** (모수 × lift 효과).  
→ 캠페인 ROI 기준: light 우선 타게팅 권고.

### Step 7 · 최종 의사결정
**조건부 론칭 권고 (Conditional Go)**
1. SRM 원인 규명 후 배정 로직 재검증
2. opt-out 허용 임계값 사전 정의 (예: +0.5%p)
3. 론칭 후 2주간 opt-out 일별 모니터링

---

## DGP 핵심 설계

```python
logit(p_treat) = logit(p_control) + tau_max * clarity * novelty(t)
```

| 구성 요소 | 설명 |
|---|---|
| `clarity` | 등급별 Beta 분포로 추출한 선호 명확도 (잠재 변수) |
| `novelty(t)` | 할당 시점 감쇠 함수 `1 + exp(−t/10)` |
| `pre_purchases` | Poisson 분포 사전 공변량 — CUPED 소재 역할 |
| SRM | `ASSIGN_P_TREAT = 0.513` (의도적 불균형) |
| Guardrail | opt-out `+0.3%p` 추가 (treatment) |

---

## CUPED 안티패턴 시연 (`cuped.py`)

공변량으로 **처치 후 변수**(clicked)를 잘못 사용하면 ATE가 편향되는 케이스를 수치로 시연.

```
올바른 ATE (pre_purchases 사용): +1.55%p
잘못된 ATE (clicked 사용):       +0.3x%p  ← 처치효과가 깎여 편향
```

---

## 실행 방법

```bash
pip install numpy pandas scipy matplotlib jupyter

python generate_ab_data.py      # ab_push_experiment.csv 생성
python cuped.py                 # CUPED 분산 감소 출력
jupyter notebook ab_test_analysis.ipynb  # 전체 분석 노트북
```

---

## 기술 스택

Python · NumPy · pandas · SciPy · Matplotlib · Jupyter Notebook
