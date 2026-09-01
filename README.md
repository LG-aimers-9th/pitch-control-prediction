# ⚾ Pitch Control Prediction

> 2019–2024년 프로야구 투구 이력으로 2025년 각 투구의 제구 성공 확률을 예측한 LG Aimers 9기 해커톤 프로젝트

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-6_seed-FFCC00)
![Neural Network](https://img.shields.io/badge/Neural_Network-5_seed-EE4C2C?logo=pytorch&logoColor=white)
![Result](https://img.shields.io/badge/Final-367th-0B7285)

## 대회 결과

| 구분 | 결과 |
|---|---:|
| **팀 최종 점수** | **1,043점** |
| **최종 순위** | **367위** |
| 개인 최고 모델 | **V19 · 1,026점** |
| 개인 이전 최고 | V14 · 1,012.83점 |
| 개인 최고 개선폭 | V14 대비 **+13.17점** |

팀 제출은 **1,043점으로 367위**를 기록하며 대회를 마무리했다. 이 저장소에서 재현한 개인 실험 중 최고 성능은 **V19 Mixture-of-Experts의 1,026점**이다.

![주요 모델 리더보드 성능 변화](docs/images/final-leaderboard-progress.svg)

## 문제 정의와 검증 전략

목표는 `control_success`를 0/1로 분류하는 것이 아니라, 각 투구가 제구에 성공할 **확률**을 예측하는 것이다. 확률의 정확도를 평가하므로 적중률뿐 아니라 예측의 보정(calibration)도 중요하다.

| 항목 | 설계 |
|---|---|
| 학습 데이터 | 2019–2024년 투구 데이터, 약 147만 행 |
| 예측 대상 | 2025년 투구별 `control_success=1` 확률 |
| 핵심 검증 | 과거로 학습하고 다음 시즌을 평가하는 시간 순서 홀드아웃 |
| 최종 로컬 검증 | 2023년까지 학습 → 2024년 blind 평가 |
| 보조 지표 | Brier Score, Brier Skill Score, Log Loss, ROC-AUC, Calibration |
| 누수 방지 | 누적 통계는 해당 시점 이전 기록만 사용, 잔차 모델은 시간 OOF 예측만 사용 |

무작위 분할은 사용하지 않았다. 2019–2023년 평균 성공률은 `53.16%`, 2024년은 `48.61%`로 시즌 드리프트가 컸기 때문이다. 랜덤 분할로 과거와 미래를 섞으면 실제 2025년 일반화 성능을 과대평가할 수 있다.

## 전체 실험 과정

| 단계 | 핵심 아이디어 | 실제/확인 점수 | 결론 |
|---|---|---:|---|
| V0 | 상수 모델·Logistic Regression으로 파이프라인 검증 | 로컬 Brier `0.250031` | 재현 가능한 기준선 확보 |
| V1–V6 | CatBoost, 최근 시즌 가중, Optuna, 확률 보정 | Public `190`부터 개선 | 시간 검증과 calibration의 중요성 확인 |
| V9 | 상황·시즌 누적 피처 92개, CatBoost | `988.9368` | 강한 기본 모델 확립 |
| V10 | 6-seed CatBoost + 450-tree 10% 혼합 | `991` | seed 평균으로 분산 축소 |
| V11 | 시간 OOF 잔차 CatBoost | `995.0706` | 반복되는 오차 패턴 교정 |
| V13 | R/F 리그별 고정 offset | `988` | 새 시즌에서 과보정되어 폐기 |
| V14 | CatBoost 6개 + 멀티태스크 NN 5개 | `1,012.83` | 강한 이종 앙상블 기준선 |
| V15 | R리그 Factorization Machine 혼합 | `950점대` | NN과 이득이 중복되어 폐기 |
| V16 | 정규화 NN 교체 | `989.8607` | 로컬 개선이 실전에 전이되지 않음 |
| V18 | V14 + 시간 OOF residual expert | 로컬 `+25.18` | 기존 강한 모델은 보존하고 오차만 보정 |
| **V19** | **V18 + 계층형 Bayesian residual lookup** | **1,026** | **개인 최고 모델** |
| V20 | V19 보정 강도 공동 탐색 | 미제출 | 대회 종료로 연구 후보로 남김 |

핵심 전환점은 “새 모델로 전부 교체”하는 방식에서 **검증된 V14를 보존하고, 서로 다른 방식으로 남은 오차만 교정**하는 방식으로 바꾼 것이다. V13·V15·V16의 실패도 삭제하지 않고 일반화 실패 사례로 남겼다.

## Best Model — V19 Mixture-of-Experts (1,026점)

### 1. 전체 구조

```mermaid
flowchart LR
    A[원본 투구 데이터] --> B[시점 안전 피처 엔지니어링]
    B --> C[CatBoost 6 seeds]
    B --> D[Multi-task NN 5 seeds]
    C --> E[V14 baseline<br/>75% CatBoost + 25% NN]
    D --> E
    E --> F[확률 보정<br/>logit offset]
    F --> G[시간 OOF residual CatBoost]
    F --> H[계층형 Bayesian residual lookup]
    G --> I[정규시즌 · 8월까지 gate]
    H --> I
    F --> J[V19 최종 확률]
    I --> J
```

최종 예측은 개념적으로 다음과 같다.

```text
p_V19 = calibrated(V14)
      + 0.25 × residual_catboost
      + 0.15 × hierarchical_residual_lookup
```

두 잔차 보정은 정규시즌(`game_type=R`)의 8월 이전 투구에만 적용하고, 마지막 확률은 `[0.001, 0.999]` 범위로 제한했다. 적용 범위를 제한해 시즌 후반이나 다른 리그로 보정이 무리하게 전이되는 위험을 줄였다.

### 2. 피처 엔지니어링

| 피처 그룹 | 대표 피처 | 의도 |
|---|---|---|
| 경기 상황 | 볼·스트라이크 카운트, 아웃카운트, 이닝, 점수 차, 주자 상태 | 같은 투수라도 압박과 선택지가 달라지는 상황 표현 |
| 투타 관계 | 투수·타자 손잡이, 좌우 조합, 투수×타자손 | platoon 효과와 상대 유형 반영 |
| 구종·투구 맥락 | 구종, 이전 투구 및 타석 흐름, 경기 유형 | 투구 선택과 연속 상황 표현 |
| 시즌 누적 | 투수·타자의 시즌 내 성공률·표본 수 | 현재 폼과 표본 신뢰도 반영 |
| 커리어 프로필 | 최근 1·2·3시즌 성공률, 장기 평균, 추세, 변동성 | 단기 폼과 장기 실력 분리 |
| 팀·리그 | 투수/타자 팀, R/F 리그, 월 | 환경 차이와 시즌 진행 효과 반영 |
| 기준 모델 출력 | baseline probability, logit, `p(1-p)` | 잔차 모델이 오차의 크기와 불확실성을 학습 |

선수 ID처럼 고유값이 많은 범주는 선형 모델에서 one-hot으로 쓰지 않고 CatBoost의 범주형 처리 또는 신경망 임베딩으로 학습했다. 누적·커리어 통계는 평가 시점 이후의 결과를 참조하지 않도록 과거 기록만 집계했다.

### 3. V14 기반 앙상블

- **CatBoost 6-seed 평균**: 비선형 상호작용과 고카디널리티 범주형을 안정적으로 처리한다. 여러 seed의 평균으로 단일 모델의 분산을 줄였다.
- **멀티태스크 신경망 5-seed 평균**: 선수·팀 범주를 저차원 embedding으로 표현하고, 제구 성공과 보조 타깃을 함께 학습한다. 트리와 다른 귀납 편향을 제공한다.
- **혼합 비율**: CatBoost `75%` + Neural Network `25%`.
- **확률 보정**: 확률 자체가 평가되므로 학습 데이터만으로 정한 logit offset을 적용했다.

이 구조만으로 V14가 `1,012.83점`을 기록했다. V19는 이 강한 기반을 다시 학습하거나 교체하지 않고 그대로 고정했다.

### 4. 시간 OOF residual expert

기준 모델의 예측을 `p_base`, 실제값을 `y`라 하면 잔차는 `r = y - p_base`다. CatBoostRegressor가 원본 피처와 `p_base`, `logit(p_base)`, `p_base(1-p_base)`를 입력으로 받아 잔차를 예측한다.

잔차 학습에는 in-sample 예측을 쓰지 않았다. 2023년까지의 **시간 OOF 예측 오차**로만 학습하고 2024년을 blind fold로 평가했다. 이 expert는 V14 CatBoost component 대비 로컬에서 약 **+25.18점**의 이득을 보였다.

### 5. 계층형 Bayesian residual lookup

트리 모델이 놓치는 반복적인 세부 집단 오차를 다음 순서로 조회했다.

1. `pitcher × batter hand × game type`
2. `pitcher × base state × game type`
3. `pitcher team × batter hand × game type`
4. `pitcher hand × count × game type`
5. `league × count × batter hand`

각 셀은 원시 성공률이 아니라 **시간 OOF 잔차의 평균**을 저장한다. 표본 100개 미만인 셀은 사용하지 않고, strength 100의 전역 사전분포로 축소한다.

```text
cell correction = (residual sum + 100 × global residual mean)
                  / (cell count + 100)
```

구체적인 조합이 충분한 표본을 가지면 먼저 사용하고, 그렇지 않으면 더 일반적인 조합으로 후퇴한다. 이 lookup은 2024 blind audit에서 독립 최적점 기준 약 **+7.65점**을 추가로 만들었고, 최종 V19에서는 전이 위험을 고려해 가중치를 `0.15`로 낮췄다.

![V19 로컬 보정 이득](docs/images/v19-local-gain.svg)

V19 설정을 같은 기준으로 재현한 로컬 이득은 `+30.9253점`이었다. 실제로도 이전 확인 최고 V11 `995.0706`에서 V19 `1,026`으로 약 `+30.93점` 상승했다. 로컬 개선폭과 실전 개선폭이 거의 일치했다는 점이 이번 프로젝트에서 가장 의미 있는 결과다.

## 잘된 것과 실패에서 배운 것

| 관찰 | 근거 | 배운 점 |
|---|---|---|
| 시간 검증이 랜덤 검증보다 중요했다 | 시즌별 성공률과 최근 fold 성능이 크게 변함 | 미래 시즌 문제는 반드시 시간 순서로 검증 |
| 이종 앙상블이 강했다 | V14 `1,012.83점` | 트리와 NN의 서로 다른 오차가 상쇄됨 |
| 기준 모델 보존 + 잔차 보정이 전이됐다 | V19 `1,026점` | 강한 모델을 흔들기보다 반복 오차만 작게 수정 |
| 리그별 고정 보정은 실패했다 | V13 `988점` | 과거 집단 평균 차이가 미래 모델 오차와 같지는 않음 |
| 로컬 성능만으로 모델 교체하면 위험했다 | V15 `950점대`, V16 `989.86점` | 여러 시간 fold와 실제 제출 근거를 함께 확인 |
| 축소된 계층 lookup이 안정적이었다 | 최소 표본 100, prior strength 100 | 세분화보다 표본 신뢰도와 안전한 fallback이 중요 |

## 저장소 구조

```text
pitch-control-prediction/
├── notebooks/        # EDA부터 V20까지 실험 과정
├── src/              # 공통 피처·모델링·평가·보정 코드
├── scripts/          # 버전별 학습, 검증, 제출 패키지 생성
├── tests/            # 시간 누수, 피처 정합성, ZIP 추론 테스트
├── docs/             # 후반 실험의 설계와 채택/제외 근거
├── docs/images/      # README 시각화
├── PROJECT_PLAN.md   # 초기 로드맵과 실험 기준
└── requirements.txt
```

| 목적 | 파일 |
|---|---|
| 데이터·EDA | `notebooks/00_data_and_eda.ipynb` |
| V9 피처와 모델 | `src/v9_features.py`, `scripts/issue17_v9_reproduction.py` |
| 시간 OOF 잔차 모델 | `scripts/issue21_oof_residual.py` |
| V14 원본 검증 | `scripts/issue24_recover_v14.py` |
| V18 residual expert 결합 | `scripts/issue28_build_v18_submission.py` |
| V19 계층 lookup 생성 | `scripts/issue29_build_lookup.py` |
| V19 제출 패키지 생성 | `scripts/issue29_build_v19_submission.py` |
| V19 상세 기록 | `docs/issue29_v19_mixture_lookup.md` |

## 실행 방법

```bash
pip install -r requirements.txt
pytest -q
```

원본 대회 데이터와 학습 산출물은 용량 및 라이선스 문제로 Git에 포함하지 않았다. 각 스크립트는 프로젝트 루트의 `data/`, `outputs/`, `submissions/` 디렉터리를 기준으로 실행한다.

## 마무리

최종 순위는 **1,043점, 367위**였다. 개인 실험에서는 V19가 **1,026점**으로 가장 좋았다. 단순히 모델을 복잡하게 만드는 것보다 시간 누수를 막고, 강한 기준 모델을 보존하며, 반복되는 잔차만 신뢰도 있게 보정하는 것이 더 좋은 일반화로 이어졌다.
