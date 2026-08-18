# 투구 제구 성공 확률 예측 프로젝트 실행 계획

## 1. 프로젝트 목표

2019~2024년 데이터를 이용해 2025년 각 투구의 `control_success=1` 확률을 예측한다. 단일 최종 모델만 제시하지 않고, V0부터 V6까지 한 가지씩 개선하면서 성능 향상 과정과 판단 근거를 남긴다.

최종 모델은 다음 조건을 함께 만족하는 버전으로 선택한다.

1. 2024년 홀드아웃 Brier Score가 낮다.
2. 공식 Brier Skill Score가 높다.
3. 시간 Fold 사이의 성능 편차가 작다.
4. 예측 확률이 실제 성공률과 잘 보정되어 있다.
5. 같은 seed에서 결과가 재현된다.

## 2. 간소화된 폴더 구조

```text
pitch-control-prediction/
├── data/                         # 원본 CSV, Git 제외
├── notebooks/
│   ├── 00_data_and_eda.ipynb
│   ├── 01_v0_baseline.ipynb
│   ├── 02_v1_feature_model.ipynb
│   ├── 03_v2_optuna.ipynb
│   ├── 04_v3_ensemble_calibration.ipynb
│   └── 05_final_submission.ipynb
├── src/
│   ├── utils.py                  # 로딩·평가·제출 검사
│   ├── features.py               # 버전별 피처 생성
│   └── modeling.py               # 시간 검증·모델·Optuna·앙상블
├── outputs/                      # 실험표·Optuna DB·그래프, Git 제외
├── submissions/                  # 버전별 제출 파일, Git 제외
├── tests/
│   └── test_pipeline.py
├── PROJECT_PLAN.md
├── requirements.txt
└── README.md
```

노트북은 실험 과정과 해석을 보여주는 문서다. 두 번 이상 쓰는 로직만 `src/`로 옮긴다. 모델마다 소스 파일을 새로 만들지 않는다.

## 3. 버전 로드맵

| 버전 | 핵심 변경 한 가지 | 모델 | 성공 판단 |
|---|---|---|---|
| V0-0 | 전체 평균 확률 | Constant | 기준 Brier 확인 |
| V0-1 | 최소 학습 파이프라인 | Logistic Regression | V0-0보다 개선 |
| V1 | 비선형·범주형 학습 | CatBoost 기본값 | V0-1보다 개선 |
| V2 | 야구 도메인 피처 | CatBoost | V1보다 안정적 개선 |
| V3 | 하이퍼파라미터 최적화 | Optuna CatBoost | 시간 CV와 2024 모두 개선 |
| V4 | 다른 계열 모델 추가 | Optuna LightGBM | 단독 성능 또는 예측 다양성 확보 |
| V5 | 모델 결합 | 가중 앙상블 | 단일 최고 모델보다 개선 |
| V6 | 확률 품질 개선 | 앙상블 + Calibration | Brier와 보정 곡선 개선 |
| Final | 전체 데이터 재학습 | 최우수 버전 | 제출 검사 전부 통과 |

버전별로 모델·피처·튜닝을 동시에 바꾸지 않는다. 한 번에 하나의 핵심 변경만 적용해야 성능이 변한 이유를 설명할 수 있다.

## 4. 공통 검증 설계

### 4.1 최종 로컬 홀드아웃

- 학습: 2019~2023년
- 검증: 2024년

2024년은 2025년 테스트 상황을 흉내 내는 최종 모의시험이다. 피처 선택과 Optuna trial마다 반복해서 2024년 결과를 보고 의사결정하지 않는다.

### 4.2 Optuna 내부 시간 Fold

| Fold | 학습 | 검증 |
|---|---|---|
| 1 | 2019~2020 | 2021 |
| 2 | 2019~2021 | 2022 |
| 3 | 2019~2022 | 2023 |

무작위 KFold를 사용하지 않는다. 모든 Fold에서 검증 시즌보다 과거인 행만 학습에 사용한다.

### 4.3 공통 지표

- Brier Score: 주 비교 지표, 낮을수록 좋음
- Brier Skill Score: 공식 보고 지표, 높을수록 좋음
- Log Loss: 지나친 확신 확인
- ROC-AUC: 순위 판별력 참고
- Calibration curve: 확률 보정 상태 확인
- Fold 평균과 표준편차: 시간 안정성 확인

Optuna objective는 Fold 평균 Brier Score 최소화로 통일한다.

## 5. 노트북별 세부 작업

### 5.1 `00_data_and_eda.ipynb`

#### 목적

데이터가 정상인지 확인하고 이후 모든 버전이 공유할 검증 규칙과 피처 처리 원칙을 결정한다.

#### 작성 순서

1. 프로젝트 경로와 seed 설정
2. `train.csv`, `test.csv`, `sample_submission.csv`, `trackman_history.csv` 로드
3. 행·열 개수, 자료형, 중복, 결측치, 무한대 확인
4. train/test 컬럼과 `row_id` 순서 검사
5. 전체 및 시즌별 타깃 비율 확인
6. 카운트·이닝·주자·손잡이·선수별 성공률 분석
7. train 2024와 test 2025의 주요 피처 분포 비교
8. test에만 등장하는 투수·타자 비율 확인
9. `trackman_history.csv`의 ID가 train ID와 공식적으로 연결 가능한지 확인
10. 최종 홀드아웃과 Optuna Fold 행 개수 출력

#### 필수 그래프

- 시즌별 `control_success` 평균
- 볼-스트라이크 카운트별 성공률 heatmap
- 주자 상태별 성공률
- `asof_pitcher_n` 구간별 성공률
- 주요 연속형 변수의 train/test 분포
- 결측치 비율 상위 컬럼

#### 완료 기준

- 스키마 검사가 모두 통과한다.
- 데이터 누수 위험 컬럼을 문서로 남긴다.
- 범주형 컬럼 목록을 확정한다.
- 2024 홀드아웃과 시간 Fold가 비어 있지 않다.

### 5.2 `01_v0_baseline.ipynb`

#### V0-0 상수 모델

학습 데이터의 타깃 평균을 모든 검증 행에 예측한다. 이후 모든 모델이 넘어야 하는 기준값이다.

#### V0-1 Logistic Regression

1. `row_id`와 타깃 분리
2. 범주형 One-Hot Encoding
3. 수치형 결측치 중앙값 처리
4. 필요 시 수치형 표준화
5. 2019~2023 학습, 2024 검증
6. Brier, BSS, Log Loss, calibration curve 기록
7. `submission_v0_logistic.csv` 생성 및 형식 검사

#### 비교 실험

- 선수 ID 제외 Logistic
- 선수 ID를 범주형으로 포함한 Logistic

#### 완료 기준

- 데이터 로드부터 제출 생성까지 한 번에 실행된다.
- V0-1이 V0-0보다 좋아지는지 확인한다.
- 결과를 `outputs/experiments.csv`에 기록한다.

### 5.3 `02_v1_feature_model.ipynb`

#### V1 기본 CatBoost

원본 피처만 사용한다. 문자열, 선수 ID, 팀 ID, 손잡이, 카운트는 범주형 후보로 지정한다. `row_id`는 제외한다.

초기값:

```python
CatBoostClassifier(
    iterations=1000,
    learning_rate=0.03,
    depth=7,
    loss_function="Logloss",
    random_seed=42,
    allow_writing_files=False,
    verbose=100,
)
```

#### V2 피처 그룹 실험

| 세부 버전 | 추가 피처 | 가설 |
|---|---|---|
| V2-A | count_state, full count, 투수/타자 유리 카운트 | 카운트가 제구 전략을 바꾼다 |
| V2-B | 빈 루, 득점권, 만루, 주자 압박 | 주자 상황이 투구 선택에 영향을 준다 |
| V2-C | 동점, 점수 차, 후반 이닝, high leverage | 경기 압박이 제구에 영향을 준다 |
| V2-D | 최근 1·3·5경기 평균과 추세 | 최근 컨디션이 누적 평균을 보완한다 |
| V2-E | 경험량 log, 구종 집중도, 손잡이 조합 | 표본 신뢰도와 상성이 영향을 준다 |

V1 모델 설정은 고정하고 피처 그룹만 하나씩 누적한다. Fold 평균 또는 2024 성능이 악화되는 그룹은 제거한다.

#### 완료 기준

- V1과 모든 V2 세부 버전이 같은 검증 조건을 사용한다.
- 최고 피처 조합을 `build_features(version="best")`로 고정한다.
- 최고 피처 목록과 제거 이유를 노트북에 적는다.

### 5.4 `03_v2_optuna.ipynb`

#### V3 Optuna CatBoost

V2의 최고 피처를 고정하고 다음 범위를 탐색한다.

```text
iterations: 500~2000
learning_rate: 0.01~0.15, log
depth: 4~10
l2_leaf_reg: 1~30, log
random_strength: 0~3
bagging_temperature: 0~5
border_count: 64~255
```

#### V4 Optuna LightGBM

```text
learning_rate: 0.005~0.1, log
num_leaves: 15~127
max_depth: 3~12
min_child_samples: 20~300
subsample: 0.6~1.0
colsample_bytree: 0.6~1.0
reg_alpha: 1e-8~10, log
reg_lambda: 1e-8~30, log
```

#### Optuna 실행 단계

1. 3 trials로 전체 함수 스모크 테스트
2. 30 trials로 범위와 실행 시간 점검
3. 각 모델 100 trials 정식 실행
4. 시간이 충분하면 좋은 구간을 좁혀 100 trials 추가
5. 상위 10개 trial의 파라미터 안정성 확인
6. 최적 파라미터로 2019~2023 재학습 후 2024 한 번 평가

설정:

```python
sampler = optuna.samplers.TPESampler(seed=42)
pruner = optuna.pruners.MedianPruner()
study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
```

안정성을 위해 처음에는 `study.optimize(..., n_jobs=1)`을 사용한다. 모델 내부 스레드와 Optuna 병렬화를 동시에 크게 설정하지 않는다.

#### 저장물

- `outputs/optuna/catboost_study.db`
- `outputs/optuna/lightgbm_study.db`
- 각 모델 `best_params.json`
- optimization history와 parameter importance 그래프
- Fold별 Brier 표

#### 완료 기준

- study가 SQLite로 저장되어 중단 후 재개 가능하다.
- V3/V4가 V2보다 좋아졌는지 동일 조건으로 비교한다.
- 최고 trial 하나뿐 아니라 Fold 표준편차도 검토한다.

### 5.5 `04_v3_ensemble_calibration.ipynb`

#### V5 가중 앙상블

V3 CatBoost와 V4 LightGBM의 시간 Fold OOF 예측을 저장한다. 동일 행에 대한 두 예측의 상관계수와 오차 차이를 확인한다.

```python
pred = weight * catboost_pred + (1 - weight) * lightgbm_pred
```

가중치 0.0~1.0을 0.05 간격으로 먼저 탐색하고, 필요하면 별도 Optuna study로 미세 조정한다. 2024 정답만 보고 가중치를 정하지 않는다.

#### V6 확률 보정

다음을 OOF 예측 기준으로 비교한다.

- 보정 없음
- Platt scaling
- Isotonic regression

보정기는 모델 학습에 사용되지 않은 예측으로 학습한다. Brier Score와 calibration curve가 모두 좋아질 때만 채택한다.

#### 완료 기준

- 단일 모델, 앙상블, 보정 앙상블을 동일 표로 비교한다.
- 선택한 가중치와 보정 방법을 고정한다.
- 보정이 나쁘면 V5를 최종 후보로 유지한다.

### 5.6 `05_final_submission.ipynb`

새 실험을 하지 않고 확정된 설정만 재현한다.

1. `outputs/experiments.csv`에서 V0~V6 결과표 출력
2. 최종 버전과 선택 이유 기록
3. 2019~2024 전체 train으로 모델 재학습
4. test에 동일한 `build_features` 적용
5. 필요 시 앙상블과 확률 보정 적용
6. 확률을 0~1 범위로 제한
7. sample submission에 test 순서 그대로 기록
8. 행 수, 컬럼, `row_id`, NaN, 확률 범위 검사
9. `submissions/submission_final.csv` 저장

## 6. 실험 기록 규칙

모든 실행 결과를 `outputs/experiments.csv`에 한 줄씩 기록한다.

| 컬럼 | 내용 |
|---|---|
| version | V0-0, V0-1, V1, V2-A 등 |
| experiment_name | 사람이 읽을 수 있는 이름 |
| model | constant/logistic/catboost/lightgbm/ensemble |
| feature_version | raw/count/best 등 |
| validation | temporal_cv 또는 holdout_2024 |
| parameters | 핵심 파라미터 JSON |
| brier_score | 낮을수록 좋음 |
| brier_skill_score | 높을수록 좋음 |
| log_loss | 보조 지표 |
| fold_std | 시간 안정성 |
| training_time | 비용 비교 |
| selected | 다음 버전 채택 여부 |
| notes | 가설, 결과 해석, 다음 행동 |

각 실험은 반드시 다음 네 문장을 남긴다.

1. 무엇을 바꿨는가?
2. 왜 바꿨는가?
3. 성능이 얼마나 변했는가?
4. 다음 버전에 유지할 것인가?

## 7. 테스트 계획

`tests/test_pipeline.py`에서 최소한 다음을 자동 검사한다.

- 완벽한 예측의 Brier Score가 0인지
- 상수 평균 예측의 BSS가 0인지
- 시간 Fold가 미래 데이터를 학습에 포함하지 않는지
- 피처 생성 후 행 수와 순서가 유지되는지
- train/test에 같은 피처가 만들어지는지
- 앙상블 확률이 올바른지
- 제출 컬럼과 `row_id` 순서가 맞는지
- 제출 확률에 NaN이나 0~1 범위 밖 값이 없는지

실험 전에는 데이터 일부로 스모크 테스트한다.

1. train 10,000행으로 모델 학습
2. Optuna 3 trials 실행
3. `predict_proba` 출력 확인
4. 임시 제출 파일 생성 및 검사
5. 성공한 뒤 전체 데이터 실행

## 8. 제출 및 버전 관리

권장 제출 파일:

```text
submission_v0_logistic.csv
submission_v1_catboost.csv
submission_v2_features.csv
submission_v3_optuna_catboost.csv
submission_v5_ensemble.csv
submission_final.csv
```

모든 실험을 리더보드에 제출하지 않는다. 로컬 시간 검증에서 의미 있게 개선된 버전만 제출한다. Public 점수는 모델 선택의 유일한 기준으로 사용하지 않는다.

## 9. 최종 발표 흐름

```text
V0  선형 베이스라인으로 기준 성능과 파이프라인 확보
 ↓
V1  CatBoost로 비선형 관계와 범주형 변수 학습
 ↓
V2  야구 상황 및 최근 성적 피처로 도메인 정보 추가
 ↓
V3  Optuna로 CatBoost 최적화
 ↓
V4  Optuna LightGBM으로 다른 오차 구조 확보
 ↓
V5  두 모델을 가중 앙상블
 ↓
V6  확률 보정으로 Brier Score 개선 검증
 ↓
Final  가장 안정적인 버전을 전체 데이터로 재학습하여 제출
```

성과는 최고 점수만 보여주지 않는다. 버전별 가설, 실패한 실험, Fold 안정성, calibration 개선까지 함께 제시해 최종 선택이 우연이 아니라는 점을 보여준다.
