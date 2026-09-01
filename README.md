# ⚾ 투구 제구 성공 확률 예측

2019~2024년 투구 데이터를 학습하여 2025년 각 투구의 `control_success=1` 확률을 예측한다.

복잡한 모델을 한 번에 만드는 대신 V0부터 Final까지 한 가지씩 개선하며 **무엇을 바꿨고, 왜 좋아졌는지** 기록한다.

## 🚦 이슈 3 이후 로드맵

| 이슈 | 버전 | 핵심 작업 | 완료 판단 | 상태 |
|---|---|---|---|---|
| [#3](https://github.com/LG-aimers-9th/pitch-control-prediction/issues/3) | V0-0·V0-1 | 상수 모델과 Logistic Regression 기준선 구축 | 전체 학습·평가·제출 흐름 통과 | ✅ 완료 |
| [#4](https://github.com/LG-aimers-9th/pitch-control-prediction/issues/4) | V1·V2 | CatBoost·최근 시즌 일반화·코드 제출 | 최근 시즌 개선과 제출 실행 통과 | ✅ 구현 완료 |
| [#5](https://github.com/LG-aimers-9th/pitch-control-prediction/issues/5) | V3·V4 | Optuna CatBoost·LightGBM 최적화 | 시간 Fold와 2024 성능 개선 | 🚧 진행 중 |
| [#6](https://github.com/LG-aimers-9th/pitch-control-prediction/issues/6) | V5·V6 | 공식 기준 감사·세 모델 비교·확률 보정 | 2024 BSS 725.8·제출 ZIP 검증 | ✅ 구현 완료 |
| [#7](https://github.com/LG-aimers-9th/pitch-control-prediction/issues/7) | Final | 전체 재학습과 최종 제출 | 재현성·제출 검사 통과 | 📝 예정 |
| [#17](https://github.com/LG-aimers-9th/pitch-control-prediction/issues/17) | V9+ | 공개 988~990점 V9 재현·커리어 피처·seed 앙상블 | 2024 BSS 799.8·독립 ZIP 추론 통과 | ✅ 구현 완료 |
| [#19](https://github.com/LG-aimers-9th/pitch-control-prediction/issues/19) | V10 | V9 고정 기준·피처 그룹·안정성 Optuna | 도전형 공개 991점·독립 ZIP 검증 | ✅ 완료 |
| 신규 브랜치 | V11 | 991점 기준 시간 OOF 잔차 교정 | 공개 995점·2024 R 6.19 개선 | ✅ 완료 |
| 신규 브랜치 | V12 | 잔차 seed·강도·월·투수 신뢰도 통합 | 2023 7~10월 11.70 개선 | 🚧 제출 확인 중 |
| 신규 브랜치 | V13 | 평균 보존 R/F 리그 간격 보정 | Public 988점 | ❌ 실전 실패·폐기 |
| 신규 브랜치 | V14 복구 | CatBoost 6시드 + 멀티태스크 NN 5시드 | Public 1012.83점 | ✅ 현재 안전 기준 |
| 신규 브랜치 | V15 FM | V14 + R리그 전용 Factorization Machine | 2023·2024 R 동시 개선 | 🧪 10% 안전형·20% 도전형 |
| 신규 브랜치 | V16 NN | 3-epoch AdamW·임베딩 정규화·교차 피처·5시드 | 4-fold 평균 +19.3 vs Cat | 🧪 새 제출 후보 |

### 🎯 현재 기준 성능

| 모델 | Brier ↓ | Log Loss ↓ | ROC-AUC ↑ | 피처 수 | 선택 |
|---|---:|---:|---:|---:|---|
| V0-0 상수 모델 | 0.251875 | 0.696904 | 0.500000 | 0 | 기준선 |
| V0-1 Logistic · 선수 ID 제외 | **0.250031** | **0.693242** | **0.525075** | 115 | ✅ 선택 |
| V0-1 Logistic · 선수 ID 포함 | 0.251701 | 0.696738 | 0.519213 | 1,568 | ❌ 제외 |
| V1 Raw CatBoost | 0.249606 | 0.692360 | 0.518905 | 47 | 첫 코드 제출 · 공개 190점 |
| Issue 4 개선 CatBoost · alpha 0.70 | **0.249542** | - | **0.534921** | 44 | ✅ 새 제출 후보 |
| Issue 6 수정 CatBoost | 0.248076 | 0.689285 | 0.547558 | 47 | 세 후보 중 선택 |
| Issue 6 확률 보정 CatBoost | **0.247994** | **0.689121** | **0.547558** | 47 | ✅ 최종 제출 후보 |
| Issue 17 기존 V9 재현 | 0.247919 | 0.688970 | **0.550798** | 92 | 공개 988~990점 기반 |
| Issue 17 B+ seed 1 | 0.247889 | 0.688910 | 0.550501 | 117 | 커리어 피처 추가 |
| Issue 17 선택형 앙상블 + 보정 | **0.247809** | **0.688748** | 0.550761 | 92·117 | ✅ 새 제출 후보 |
| V10 450-tree 10% 도전형 | - | - | - | 92 | 공개 **991점** |
| V11 OOF 잔차 교정 | 기준 대비 **-0.0000619** (2024 R) | - | - | 기준 + 잔차 | ✅ 새 제출 후보 |
| V12 잔차 통합 고도화 | 기준 대비 **-0.0001170** (2023 7~10월 R) | - | - | 기준 + 2-seed 잔차 | ✅ 새 제출 후보 |

> 현재 최근 시즌 로컬 기준은 이슈 17의 **Brier Score 0.247809, BSS 799.8**이다. 기존 V9의 공개 점수는 약 988~990점이지만, 개선 모델의 공개 점수는 실제 제출 후 확인한다.

## 🧭 목차

- [프로젝트 한눈에 보기](#-프로젝트-한눈에-보기)
- [파일 구조](#-파일-구조)
- [이슈 1 · 데이터와 EDA](#-이슈-1--데이터와-eda)
- [이슈 2 · 공통 파이프라인](#-이슈-2--공통-파이프라인)
- [이슈 3 · V0 기준 모델](#-이슈-3--v0-기준-모델)
- [이슈 4 · CatBoost와 최근 시즌 개선](#-이슈-4--catboost와-최근-시즌-개선)
- [이슈 5 · 시간 기반 Optuna 최적화](#-이슈-5--시간-기반-optuna-최적화)
- [이슈 6 · 모델 감사와 선택형 앙상블](#-이슈-6--모델-감사와-선택형-앙상블)
- [이슈 17 · 990점 V9 재현과 커리어 앙상블](#-이슈-17--990점-v9-재현과-커리어-앙상블)
- [이슈 19 · V9 기반 안정성 Optuna](#-이슈-19--v9-기반-안정성-optuna)
- [V11 · 시간 OOF 잔차 교정](#-v11--시간-oof-잔차-교정)
- [V12 · 잔차 교정 통합 고도화](#-v12--잔차-교정-통합-고도화)
- [Issue 25 · V15 Factorization Machine](#-issue-25--v15-factorization-machine)
- [노트북 그래프 해석](#-노트북-그래프-해석)
- [실행 방법](#-실행-방법)
- [공통 개발 원칙](#-공통-개발-원칙)

## 🔎 프로젝트 한눈에 보기

<details open>
<summary><strong>목표와 평가 방식</strong></summary>

### 목표

- 정답 0·1을 단순 분류하는 것이 아니라 각 투구의 성공 확률을 0과 1 사이 값으로 예측한다.
- 최종 모델 하나만 남기지 않고 V0~V6의 성능 변화와 선택 근거를 기록한다.

### 검증 방식

- 학습은 2019~2023년을 사용한다.
- 최종 로컬 검증은 미래 시즌인 2024년을 사용한다.
- Optuna는 2021~2023년 expanding-window Fold를 사용한다.
- 무작위 분할은 시간 순서를 깨뜨릴 수 있으므로 사용하지 않는다.

### 평가 지표

| 지표 | 의미 | 방향 |
|---|---|---|
| Brier Score | 예측 확률과 실제값의 평균 제곱 오차를 측정한다. | 낮을수록 좋다. |
| Brier Skill Score | 기준 예측 대비 개선 정도를 확인한다. | 높을수록 좋다. |
| Log Loss | 틀린 예측에 지나치게 확신했는지 확인한다. | 낮을수록 좋다. |
| ROC-AUC | 성공과 실패의 순서를 얼마나 구분하는지 확인한다. | 높을수록 좋다. |
| Calibration | 예측 확률과 실제 성공률이 일치하는지 확인한다. | 두 값이 가까울수록 좋다. |

</details>

## 🗂️ 파일 구조

<details>
<summary><strong>프로젝트 파일과 역할 펼쳐보기</strong></summary>

```text
pitch-control-prediction/
├── README.md
├── PROJECT_PLAN.md
├── requirements.txt
├── data/                                # 원본 데이터 · Git 제외
├── notebooks/
│   ├── 00_data_and_eda.ipynb            # 이슈 1
│   ├── 01_v0_baseline.ipynb             # 이슈 3 · V0-0
│   ├── 01_v0_logistic_regression.ipynb  # 이슈 3 · V0-1
│   ├── 02_v1_feature_model.ipynb        # 이슈 4
│   ├── 03_v2_optuna.ipynb               # 이슈 5
│   ├── 04_v3_ensemble_calibration.ipynb # 이슈 6
│   ├── 05_final_submission.ipynb        # 이슈 7
│   ├── 06_v11_oof_residual_correction.ipynb # V11 잔차 교정 발전 기록
│   └── 07_v12_residual_refinement.ipynb      # V12 네 가지 통합 고도화
├── src/
│   ├── utils.py                         # 로딩·평가·기록·제출 검사
│   ├── features.py                      # 피처 생성과 정합성 검사
│   ├── modeling.py                      # 시간 분할·앙상블·확률 보정
│   ├── v9_features.py                   # V9 상황·시즌 내·커리어 피처 생성
│   └── v10_features.py                  # Optuna 후보 피처 그룹 생성
├── tests/
│   ├── test_pipeline.py                 # 공통 평가·분할·보정 검사
│   └── test_v9_features.py              # V9 피처·미래 정보 누수 검사
├── scripts/
│   ├── issue4_recent_improvements.py     # 이슈 4 최근 시즌 개선 실험
│   ├── issue5_optuna.py                  # 이슈 5 재개 가능한 시간 Fold 튜닝
│   ├── issue6_ensemble.py                # 이슈 6 모델 비교·가중치·보정·ZIP 생성
│   ├── issue17_v9_reproduction.py        # V9 재현·B+ 비교·최종 ZIP 생성
│   ├── issue19_optuna_features.py         # 안정성 목적함수 기반 피처·설정 탐색
│   ├── issue19_trackman_audit.py          # 익명 투수 ID 매칭 신뢰성 감사
│   ├── issue21_oof_residual.py             # 시간 OOF 잔차 교정 검증
│   ├── issue21_build_residual_submission.py # V11 제출 ZIP 생성
│   ├── issue22_residual_refinement.py        # V12 통합 잔차 검증
│   └── issue22_build_refined_submission.py  # V12 제출 ZIP 생성
├── docs/images/                         # README 그래프
├── outputs/                             # 실험 결과 · Git 제외
└── submissions/                         # 제출 파일 · Git 제외
```

| 경로 | 역할 |
|---|---|
| `PROJECT_PLAN.md` | V0부터 Final까지의 작업 순서와 통과 기준을 정의한다. |
| `00_data_and_eda.ipynb` | 데이터 품질, 분포와 시간 검증 원칙을 확인한다. |
| `01_v0_baseline.ipynb` | V0-0 상수 모델을 구현하고 최소 기준을 만든다. |
| `01_v0_logistic_regression.ipynb` | V0-1 비교 실험과 기준 제출 파일을 만든다. |
| `src/` | 노트북에서 반복 사용하는 공통 로직을 관리한다. |
| `tests/` | 잘못된 평가·시간 누수·제출 오류를 자동으로 감지한다. |
| `outputs/experiments.csv` | 모델 설정, 점수, 시간과 최종 선택 여부를 누적한다. |

</details>

## 🧹 이슈 1 · 데이터와 EDA

<details>
<summary><strong>핵심 작업과 유의미한 결과</strong></summary>

### 무엇을 했나?

- train/test/sample submission의 컬럼, 행 수와 `row_id` 순서를 검사한다.
- 중복, 결측치, 무한대와 타깃값을 확인한다.
- 시즌, 카운트, 주자, 손잡이와 경험량에 따른 성공률을 분석한다.
- 2019~2023년 학습과 2024년 홀드아웃 방식을 확정한다.
- 공식 ID 매핑이 확인되지 않은 Trackman 데이터는 사용을 보류한다.

### 꼭 기억할 결과

- 2019~2023년 성공률은 **53.16%**, 2024년은 **48.61%**이다.
- 최근 시즌의 성공률이 낮아 전체 데이터를 무작위로 섞으면 실제 미래 예측을 과대평가할 수 있다.
- 풀카운트 3-2의 성공률은 **49.96%**로 상대적으로 낮다.
- 투수·타자 손잡이 조합은 약 **49.09%~53.75%**의 차이를 보인다.
- 현재 test는 5행뿐이므로 2025년 전체 분포로 일반화하지 않는다.

### 이후 어디에 쓰나?

시간 기반 검증, 카운트·손잡이·경험량 피처 설계와 Trackman 사용 보류 결정에 사용한다.

</details>

## 🧰 이슈 2 · 공통 파이프라인

<details>
<summary><strong>모든 모델이 함께 사용하는 안전장치</strong></summary>

- Brier Score, BSS, Log Loss와 ROC-AUC를 같은 함수로 계산한다.
- 2019~2023년 학습·2024년 검증과 expanding-window Fold를 생성한다.
- 피처 생성 전후 행 수, 인덱스와 `row_id` 순서를 검사한다.
- 앙상블 입력의 길이, NaN, 무한대와 확률 범위를 검사한다.
- 실험 결과를 `outputs/experiments.csv`에 같은 형식으로 기록한다.
- 제출 파일의 컬럼, 행 수, ID 순서와 확률 범위를 저장 전에 검사한다.
- 자동 테스트는 **15개 모두 통과**한다.

> 이슈 2는 성능을 높이는 작업이 아니라 이후 모델을 공정하고 안전하게 비교하기 위한 기반이다.

</details>

## 🚀 이슈 3 · V0 기준 모델

### 왜 V0부터 시작하나?

CatBoost나 Optuna부터 시작하면 점수가 좋아졌을 때 모델 덕분인지 파이프라인 오류인지 구분하기 어렵다.

V0는 가장 단순하고 해석 가능한 모델로 전체 흐름을 먼저 통과하고, 이후 모델이 넘어야 할 기준을 만드는 단계이다.

```text
데이터 로딩
    ↓
2019~2023 학습 / 2024 검증 분리
    ↓
전처리 → 학습 → 확률 예측
    ↓
공통 지표 비교와 선수 ID 선택
    ↓
2019~2024 전체 재학습
    ↓
test 예측 → 제출 검증 → CSV 저장
```

### 📊 한눈에 보는 결론

![V0 모델 성능과 비용 비교](docs/images/v0-baseline-comparison.png)

- 선수 ID 제외 Logistic Regression이 **가장 낮은 Brier Score**와 **가장 높은 ROC-AUC**를 기록한다.
- 선수 ID를 추가하면 피처 수가 115개에서 1,568개로 약 **13.6배** 증가한다.
- 이번 실행에서 학습 시간은 약 55.54초에서 473.40초로 증가하지만 성능은 오히려 낮아진다.
- 따라서 V0-1에서는 선수 ID를 제외하고, CatBoost에서 다시 검토한다.

<details>
<summary><strong>1️⃣ V0-0 상수 모델</strong></summary>

2019~2023년 평균 성공률 `0.531582`를 2024년 모든 투구에 동일하게 예측한다.

| 확인 항목 | 결과 |
|---|---:|
| 2024년 실제 성공률 | 0.486105 |
| 평균 예측과 실제의 차이 | 0.045477 |
| Brier Score | 0.251875 |
| Log Loss | 0.696904 |
| ROC-AUC | 0.500000 |

상수 모델은 투구마다 다른 상황을 표현하지 못하지만, 이후 모델이 최소한 넘어야 하는 출발점이 된다.

</details>

<details>
<summary><strong>2️⃣ 선수 ID 제외 Logistic Regression</strong></summary>

### 전처리

- `row_id`와 `control_success`를 입력에서 제외한다.
- 수치형 결측치는 학습 데이터 중앙값으로 채우고 표준화한다.
- 범주형 결측치는 학습 데이터 최빈값으로 채운다.
- 범주형 피처에 One-Hot Encoding을 적용한다.
- 처음 등장한 범주는 `handle_unknown="ignore"`로 안전하게 처리한다.
- 전처리와 모델을 하나의 sklearn Pipeline으로 연결한다.

### 결과

- Brier Score가 상수 모델보다 `0.001844`, 약 **0.73%** 개선된다.
- ROC-AUC가 `0.500000 → 0.525075`로 증가한다.
- 평균 예측 확률은 `0.492721`로 2024년 실제 성공률과 약 `0.006616` 차이를 보인다.
- 모델이 상황별 확률 차이를 만들기 시작하지만 높은 확률 구간의 과대 예측은 남아 있다.

</details>

<details>
<summary><strong>3️⃣ 선수 ID 포함 비교</strong></summary>

선수 ID 포함 여부 외의 학습 기간, 전처리와 모델 설정을 같게 유지한다.

| 비교 | ID 제외 | ID 포함 | 판단 |
|---|---:|---:|---|
| Brier Score ↓ | **0.250031** | 0.251701 | ID 제외 우세 |
| ROC-AUC ↑ | **0.525075** | 0.519213 | ID 제외 우세 |
| 피처 수 | **115** | 1,568 | ID 포함 비용 증가 |
| 이번 실행 시간 | **55.54초** | 473.40초 | 환경에 따라 변동 |

선수 ID 포함 모델은 더 넓은 확률 분포를 만들지만 개별 투구를 더 정확하게 맞히지 못한다. 최대 반복 횟수에 도달하는 수렴 경고도 발생하므로 V0에서는 제외한다.

</details>

<details>
<summary><strong>4️⃣ 최종 재학습과 제출</strong></summary>

- 2024년 Brier Score가 가장 낮은 선수 ID 제외 모델을 선택한다.
- 선택 모델을 2019~2024년 전체 1,475,092행으로 다시 학습한다.
- test의 클래스 1 확률을 생성한다.
- sample submission의 `row_id` 값과 순서를 유지한다.
- 컬럼, 행 수, 중복, 결측치, 무한대와 확률 범위를 검사한다.
- `submissions/submission_v0_logistic.csv`를 저장한다.

현재 test 5행의 예측 확률은 `0.401740~0.505213`, 평균은 `0.451448`이다. 5행만으로 2025년 전체 분포를 해석하지 않는다.

</details>

### ✅ 이슈 3에서 얻은 기준

- 다음 모델은 Brier Score `0.250031`보다 낮아야 한다.
- 선수 ID는 V0 선형 모델에서는 제외하고 V1 CatBoost에서 다시 비교한다.
- 학습 데이터만 사용한 결측치 처리와 미관측 범주의 안전한 처리는 계속 유지한다.
- One-Hot Encoding과 표준화는 선형 모델용 설정이므로 CatBoost에서는 다시 결정한다.
- 높은 예측 확률 구간의 과대 예측은 V6 calibration 단계에서 다시 확인한다.

## 🌲 이슈 4 · CatBoost와 최근 시즌 개선

### 왜 첫 제출이 190점에 머물렀나?

V1 CatBoost의 과거 Fold 평균 BSS는 약 1,008점이었지만 최근 시즌으로 갈수록 성능이 급격히 떨어졌다.

| 검증 시즌 | BSS | 해석 |
|---|---:|---|
| 2021 | 1,106 | 과거 관계를 비교적 잘 학습한다. |
| 2022 | 1,880 | 가장 좋은 과거 Fold이다. |
| 2023 | 37 | 최근 시즌에서 성능이 급락한다. |
| 2024 | 80 | 시즌 드리프트가 계속된다. |
| 2025 공개 리더보드 | 190 | 제출은 성공했지만 일반화 성능이 낮다. |

과거 Fold 평균만 보면 최근 시즌 문제를 놓치기 쉽다. 따라서 개선 후보는 2023 30%와 2024 70%를 사용해 최근 시즌을 더 중요하게 비교한다.

### 📊 최근 시즌 개선 결과

![Issue 4 최근 시즌 일반화 개선](docs/images/issue4_recent_generalization.png)

- 오래된 시즌을 버리지 않고 시즌별 가중치만 낮추는 방식이 좋아진다.
- 2025에 존재하지 않는 `season` 입력을 제거하면 2024 BSS가 68에서 139로 상승한다.
- 투수·타자 ID를 제거하고 공식 `asof_*` 누적 통계를 유지하면 선수 암기가 줄어든다.
- `season`, `pitcher_id`, `batter_id`를 함께 제거한 후보의 2024 BSS는 **185**, ROC-AUC는 **0.534921**이다.
- 2021년 이후 데이터만 학습하거나 depth를 4~6으로 단순 축소하는 방식은 최종 후보보다 나쁘다.
- 확률을 기준 확률 방향으로 70%만 유지하는 alpha 0.70에서 2023·2024 최근 가중 Brier가 가장 낮다.

<details>
<summary><strong>최종 개선 설정 펼쳐보기</strong></summary>

- 반복 수는 97회를 사용한다.
- depth는 7, `l2_leaf_reg`는 3을 사용한다.
- 시즌이 한 해 오래될 때마다 가중치를 0.75배 적용한다.
- 가장 오래된 시즌도 최소 0.25의 가중치를 유지한다.
- `season`, `pitcher_id`, `batter_id`는 모델 입력에서 제외한다.
- 최종 입력 피처는 44개이다.
- 원본 확률은 alpha 0.70으로 축소한다.
- 개선 모델은 `submissions/improved_catboost_code/`에서 재현한다.
- 실제 제출 ZIP은 `submissions/submission_issue4_improved_code.zip`이다.

</details>

> 개선 모델은 2023·2024 로컬 검증에서 선택한 새 후보이다. 실제 2025 공개 점수는 데이콘 제출 후 별도로 확인한다.

## 🔧 이슈 5 · 시간 기반 Optuna 최적화

### 무엇을 개선하나?

이슈 4에서 선택한 44개 피처와 최근 시즌 학습 가중치를 고정하고 CatBoost와 LightGBM의 모델 설정만 최적화한다. 2024년을 반복해서 보지 않고 2021·2022·2023 expanding-window Fold의 평균 Brier Score로 trial을 선택한다.

```text
2019~2020 학습 → 2021 검증
2019~2021 학습 → 2022 검증
2019~2022 학습 → 2023 검증
                      ↓
          평균 Brier + Fold 표준편차 확인
                      ↓
       최종 후보 확정 후 2024 한 번 평가
```

### 🧪 현재 스모크 테스트 결과

![Issue 5 Optuna 스모크 테스트](docs/images/issue5_optuna_smoke_results.png)

| 모델 | 최적 평균 Brier ↓ | Fold 표준편차 ↓ | 실행 범위 |
|---|---:|---:|---|
| CatBoost | **0.247663** | **0.001979** | 시즌당 5천 행·3 trials |
| LightGBM | 0.247757 | 0.002207 | 시즌당 5천 행·3 trials |

- 왼쪽 그래프는 trial별 평균 Brier이며 아래쪽 점일수록 좋다.
- 오른쪽 그래프는 가로축이 시즌 Fold 표준편차, 세로축이 평균 Brier이다. 왼쪽 아래에 가까울수록 성능과 안정성이 함께 좋다.
- 이 결과는 코드·시간 Fold·SQLite 재개·조기 종료가 연결되는지 확인한 소표본 기술 시험이다.
- CatBoost와 LightGBM의 차이가 약 `0.000093`으로 작고 trial도 3개뿐이므로 최종 우열로 해석하지 않는다.
- 다음에는 30 trials로 범위와 시간을 점검하고, 전체 데이터 100 trials 뒤 2024 홀드아웃을 한 번 평가한다.

<details>
<summary><strong>이번 이슈에 추가한 안전장치 펼쳐보기</strong></summary>

- 피처·Fold·가중치 설정을 SHA-256 지문으로 저장하여 다른 실험이 같은 study에 섞이지 않게 한다.
- CatBoost와 LightGBM이 동일한 행, 피처와 최근 시즌 가중치를 사용한다.
- LightGBM 범주 코드는 각 Fold 학습 데이터에서만 만들고 검증의 새 범주는 `-1`로 처리한다.
- trial마다 Fold Brier, 평균, 표준편차, 최악 Fold, 최적 반복 수와 실행 시간을 저장한다.
- `smoke`, `quick`, `full` 모드를 서로 다른 SQLite DB에 저장한다.
- 완료 trial 수를 확인하여 중단 후 남은 trial만 이어서 실행한다.

</details>

## 🧪 이슈 6 · 모델 감사와 선택형 앙상블

### 왜 점수가 177~190점에 머물렀나?

공식 베이스라인을 다시 확인한 결과 이전 CatBoost는 수치형 ID를 범주형으로 과도하게 처리하고, `season`과 선수 ID를 제거하며, 예측을 과거 평균 `0.5126` 방향으로 축소했다. 하지만 2024 실제 성공률은 `0.4861`이므로 예측 평균이 위쪽으로 치우쳤다. 이슈 6에서는 공식 입력 구조를 기준으로 세 모델을 같은 2019~2023 학습·2024 검증에서 다시 비교한다.

### 📊 2024 검증 결과

![Issue 6 모델 감사와 앙상블](docs/images/issue6_ensemble_comparison.png)

| 후보 | Brier ↓ | BSS ↑ | ROC-AUC ↑ | 평균 예측 |
|---|---:|---:|---:|---:|
| 공식 RandomForest 재현 | 0.248767 | 416.2 | 0.539462 | 0.501218 |
| 수정 LightGBM | 0.248219 | 635.5 | 0.546022 | 0.497246 |
| 수정 CatBoost | 0.248076 | 693.0 | 0.547558 | 0.495137 |
| CatBoost + logit 절편 보정 | **0.247994** | **725.8** | **0.547558** | **0.486196** |

- 왼쪽 그래프는 BSS가 높을수록 좋은 모델임을 나타낸다.
- 오른쪽 빨간 점선은 2024 실제 성공률 `0.486105`이며, 막대 끝이 점선에 가까울수록 평균 확률 편향이 작다.
- 세 모델의 합이 1인 비음수 가중치를 연속 최적화한 결과 CatBoost `1.0`, LightGBM `0.0`, RandomForest `0.0`이 선택된다.
- 여러 모델을 억지로 평균내면 약한 예측이 섞여 Brier가 나빠지므로 0 가중치를 허용한다.
- logit 절편 `-0.036`은 예측 순위를 바꾸지 않고 전체 확률 수준만 최근 실제 성공률에 맞춘다.

<details>
<summary><strong>선택한 알고리즘과 제출 구조 펼쳐보기</strong></summary>

- 문자열인 `top_bottom`, `game_type`, `base_state`만 범주형으로 처리한다.
- `season`, 투수·타자·팀 ID와 누적 `asof_*` 정보는 수치 순서를 보존한다.
- CatBoost는 depth 7, learning rate 0.03, L2 규제 10, 377회를 사용한다.
- 전체 1,475,092행을 다시 학습하고 학습 모델만 ZIP에 포함한다.
- ZIP은 최상위에 `model/`, `requirements.txt`, `script.py`를 둔다.
- 평가 서버는 비공개 245,789행 `data/test.csv`를 읽고 `output/submission.csv`를 생성한다.
- 5행 샘플로 컬럼, ID 순서, 확률 범위와 실제 독립 추론을 확인한다.
- 최종 파일은 `submissions/submission_issue6_ensemble.zip`으로 생성한다.

</details>

> 2024 한 시즌으로 모델과 보정을 선택했으므로 2025 공개 점수가 반드시 725점 또는 1,000점이 된다는 뜻은 아니다. 다만 공식 baseline보다 높은 최근 시즌 로컬 성능과 올바른 제출 실행 경로를 함께 확인한 후보이다.

## 🚀 이슈 17 · 990점 V9 재현과 커리어 앙상블

### 무엇을 개선했나?

공개 리더보드에서 약 **988~990점**을 기록한 V9 제출 파일을 분석하여 학습 설정과 92개 피처를 재현한다. 기존 모델을 버리지 않고, 투수·타자의 최근 1시즌·2시즌·3시즌 이상 성적과 변화 방향을 나타내는 커리어 피처 25개를 추가한 B+ 모델을 함께 사용한다.

- V9 92개 피처는 경기 상황 22개와 현재 시즌 누적 정보 23개를 포함한다.
- B+ 117개 피처는 V9에 이전 시즌 성공률, 표본 수, 장기 평균, 최근 추세와 변동성을 추가한다.
- 모든 누적 피처는 해당 투구보다 과거인 정보만 사용하여 미래 정답 누수를 방지한다.
- CatBoost는 V9에서 검증된 depth 5, 300 trees를 유지한다.
- 2024 시간 홀드아웃에서 세 모델의 Brier Score를 최소화하는 비음수 가중치를 선택한다.
- 2019~2024 시즌·월 효과의 Theil–Sen 추세로 2025 목표 성공률을 추정하고, 최신 학습 시즌 예측에 고정 logit 보정을 적용한다.

### 📊 2024 검증 결과

![Issue 17 V9 재현과 커리어 앙상블](docs/images/issue17_v9_comparison.png)

| 후보 | Brier ↓ | BSS ↑ | ROC-AUC ↑ | 평균 예측 | 표준편차 |
|---|---:|---:|---:|---:|---:|
| 기존 V9 92 · seed 1 | 0.247919 | 755.6 | **0.550798** | 0.498532 | 0.042405 |
| B+ 117 · seed 1 | 0.247889 | 767.6 | 0.550501 | 0.496887 | 0.042267 |
| B+ 117 · seed 2 | 0.247929 | 751.8 | 0.550586 | 0.499002 | 0.041927 |
| B+ 두 seed 단순 평균 | 0.247893 | 766.1 | 0.550768 | 0.497944 | 0.041918 |
| 세 모델 선택형 앙상블 | 0.247885 | 769.2 | 0.550761 | 0.497398 | 0.042114 |
| 선택형 앙상블 + 블라인드 보정 | **0.247809** | **799.8** | 0.550761 | 0.493269 | 0.042116 |

- 왼쪽 그래프는 BSS가 높을수록 좋은 모델임을 나타낸다. 기존 V9보다 최종 후보가 약 **44.2** 높다.
- 오른쪽 그래프는 세 모델의 최종 가중치를 나타낸다. B+ seed 1을 중심으로 사용하되 기존 V9를 약 20% 남긴다.
- 최종 가중치는 **B+ seed 1 71.39% + B+ seed 2 8.55% + 기존 V9 20.06%**이다.
- 두 B+ seed의 예측 상관계수는 0.9831이다. 서로 비슷하지만 완전히 같지 않아 seed 2가 작은 보완 비중을 얻는다.
- 보정은 2024 실제 정답 평균에 직접 맞추지 않는다. 과거 시즌만으로 추정한 목표 평균을 사용하여 검증 정답 누수를 방지한다.

<details>
<summary><strong>선택하지 않은 방법과 이유 펼쳐보기</strong></summary>

- CatBoost 2개를 50:50으로 단순 평균하면 BSS 766.1로 선택형 앙상블의 769.2보다 낮아 사용하지 않는다.
- LightGBM 혼합은 이전 실험에서 CatBoost 단독보다 반복해서 낮아 제외한다.
- 900개 트리와 깊은 CatBoost는 2024 검증에서 과적합으로 BSS가 하락하여 제외한다.
- 구장·선발/불펜 역할 피처는 2024 검증에서 일관된 개선이 없어 제외한다.
- 확장 비율 피처는 시즌별 효과가 불안정하여 25개 커리어 피처만 추가한다.
- 2022 검증은 특정 리그 체계 변화의 영향을 크게 받아 최종 모델 선택 기준으로 사용하지 않는다.

</details>

<details>
<summary><strong>제출 패키지와 실행 검증 펼쳐보기</strong></summary>

- 최종 제출 파일은 `submissions/submission_issue17_v9.zip`으로 생성한다.
- ZIP 최상위에 `model/`, `requirements.txt`, `script.py`를 둔다.
- `model/`에는 CatBoost 3개, 시즌 시작 prior 2개, 커리어 lookup 2개와 메타데이터를 저장한다.
- 평가 서버의 245,789행 비공개 `data/test.csv`를 읽어 `output/submission.csv`를 생성한다.
- 로컬 5행 샘플 독립 추론에서 컬럼, 행 수, `row_id` 순서와 0~1 확률 범위를 모두 확인한다.
- 샘플 예측 평균은 0.459810, 표준편차는 0.041731로 기존 V9의 예측 구분력을 유지한다.

</details>

> 로컬 시간 검증과 기존 V9의 공개 점수는 개선 방향을 선택하는 근거이다. 새 모델의 실제 리더보드 점수는 `submission_issue17_v9.zip`을 제출한 뒤 확인한다.

## 🔬 이슈 19 · V9 기반 안정성 Optuna

사용자가 제공한 `LG_Aimers/work/build/submit_v9.zip`의 공개 **988.9368점 V9**를 목적함수 0의 고정 기준으로 둔다. 신규 후보가 여러 시간 Fold에서 안정적으로 이길 때만 기준 모델을 교체한다.

### Pilot에서 확인한 내용

- `2022_full`은 F리그 체제 단절로 점수가 왜곡되므로 Optuna 의사결정에서 제외한다.
- `2023_full`, `2024_full`, `2024_09_10`의 V9 대비 Brier 변화·표준편차·최악 Fold를 함께 평가한다.
- 첫 9개 trial은 V9와 각 피처 그룹 단독 효과를 같은 300트리 설정으로 비교한다.
- 이후 trial은 Optuna TPE가 피처 그룹과 보수적인 CatBoost 파라미터를 함께 선택한다.
- SQLite study를 사용하여 중단 후 남은 trial만 이어서 실행한다.

| Pilot 후보 | 안정성 목적함수 ↓ | 판단 |
|---|---:|---|
| 기존 V9 92개 | **0.00** | ✅ 기준 유지 |
| 경기 압박 10개 추가 | +7.73 | 제외 |
| 타자 최근 커리어 추가 | +11.13 | 제외 |
| 투수 최근 커리어 추가 | +11.35 | 제외 |
| 누적 신뢰도 추가 | +16.24 | 제외 |
| 타자 장기 커리어 추가 | +26.20 | 제외 |
| 투수 장기 커리어 추가 | +51.19 | 제외 |
| 범주 상호작용 추가 | +51.61 | 제외 |
| 선수×상황 조건부 이력 추가 | +88.61 | 제외 |

가장 근접한 Optuna 조합도 목적함수 `+3.25`로 V9보다 나빴다. 2023은 개선됐지만 2024 전체와 후반에서 악화되어 quick/full 확대 대상으로 선택하지 않는다.

### 전체 데이터 압박 피처 확인

Pilot 수정 후 가장 좋았던 경기 압박 피처 10개 조합을 전체 데이터에서 V9와 다시 비교했다. `2023_full`은 F리그 체제 단절 영향을 제거하기 위해 R리그 행만 채점했다.

| Fold | V9 Brier | 압박 피처 Brier | 변화 ×100,000 ↓ |
|---|---:|---:|---:|
| 2023_full R리그 | 0.248383743 | 0.248390449 | +0.671 |
| 2024_full | 0.247835397 | 0.247843505 | +0.811 |
| 2024_09_10 | 0.248393455 | 0.248348492 | -4.496 |

안정성 목적함수는 `+0.285`로 기준 0보다 나빴다. 2024 후반은 개선됐지만 2023과 2024 전체에서 악화되어 압박 피처와 앙상블을 채택하지 않고, 공개 리더보드 **988.9368점 V9**를 최종 주력으로 유지한다.

### Seed 앙상블과 도전형 모델

피처를 늘리지 않고 V9의 동일한 92개 피처·CatBoost 설정에서 seed만 6개로 늘렸다. 단일 seed 대비 Brier 변화 ×100,000은 `2023_full R리그 -0.51`, `2024_full -2.51`, `2024_09_10 -2.73`으로 세 구간 모두 개선됐다.

Linear SVM은 V9와 예측 상관이 `0.175`로 낮았지만 단독 Brier가 크게 나빴고, 2% 혼합도 2024 전체를 `+0.95` 악화시켜 제외했다.

추가로 450-tree V9 2-seed 모델을 학습했다. 단독 사용은 2024에서 악화됐으나 안정형 6-seed 90%와 10% 혼합하면 안정형 대비 `2023 -0.45`, `2024 전체 -0.14`, `2024 후반 -0.02`로 모두 소폭 개선됐다.

이 10% 도전형은 공개 리더보드에서 **991점**을 기록해 기존 V9의 **988.9368점**을 넘어섰다.

- 안정형 제출: `submissions/submission_issue19_v9_seed6.zip`
- 도전형 제출: `submissions/submission_issue19_v9_capacity_blend.zip`
- 두 ZIP 모두 `model/`, `requirements.txt`, `script.py` 구조와 독립 추론을 확인했다.

### Trackman 사용 판단

- 메인 투수 792명과 Trackman 투수 906명의 시즌×월 투구 수 지문을 비교한다.
- 손잡이가 같은 후보에 코사인 유사도와 헝가리안 전역 배정을 적용한다.
- 매칭에 사용하지 않은 구종 배합을 독립 검증값으로 사용한다.
- 고신뢰 후보는 182쌍이지만 fastball 배합 상관이 `0.463`에 그쳐 매칭을 신뢰할 수 없다.
- 잘못 연결한 물리 피처가 큰 잡음을 만들 수 있으므로 현재 Trackman 조인은 제외한다.

> Pilot의 역할은 작은 표본에서 최종 모델을 고르는 것이 아니라, 나쁜 피처를 전체 실험 전에 제거하는 것이다. 현재까지는 기존 V9가 best로 유지된다.

## 🎯 V11 · 시간 OOF 잔차 교정

공개 991점 도전형을 교체하지 않고, 시간 OOF에서 기준 모델이 반복적으로 과대·과소 예측하는 패턴만 CatBoostRegressor로 학습한다.

- 학습 정답은 `control_success - OOF 기준 확률`이며 평균을 제거한다.
- 2023 OOF R리그로 학습하고 2024 R리그에서 검증한다.
- F리그는 체제 단절 때문에 기준 예측을 그대로 유지한다.
- 2024 후반 악화를 막기 위해 R리그 3~8월에만 고정 교정을 적용한다.
- 최종 설정은 depth 4, 180 trees, learning rate 0.03, L2 60, 교정 강도 0.50이다.

| 검증 구간 | 991점 기준 대비 Brier 변화 ×100,000 ↓ |
|---|---:|
| 2023 7~10월 R리그 | -9.33 |
| 2024 전체 R리그 | -6.19 |
| 2024 9~10월 R리그 | 0.00 |

발전 과정은 `notebooks/06_v11_oof_residual_correction.ipynb`에 기록한다. 제출 후보는 `submissions/submission_issue21_v11_oof_residual.zip`이며, test 행 간 집계 없이 각 행의 피처와 기준 확률만 사용한다.

V11은 공개 리더보드에서 **995점**을 기록해 V10 도전형의 991점을 다시 개선했다.

## 🚀 V12 · 잔차 교정 통합 고도화

V11의 유효성이 공개 점수로 확인된 뒤 네 가지 확장을 하나의 모델에서 함께 탐색했다.

- 교정 강도 `0.40~0.70`
- 7월·8월 월 게이트
- 잔차 CatBoost seed 1~3개 평균
- 투수 누적 표본 수 기반 신뢰도 게이트

선택 결과는 잔차 seed 42·73 평균, alpha `0.60`, 8월 게이트, soft-100 신뢰도다. soft-100은 투수 누적 표본 수 `n`에 대해 `0.5 + 0.5 × n/(n+100)`으로 교정 강도를 완화한다.

| 검증 구간 | 995점 V11 기준 모델 대비 Brier 변화 ×100,000 ↓ |
|---|---:|
| 2023 7~10월 R리그 | -11.70 |
| 2024 전체 R리그 | -5.25 |
| 2024 9~10월 R리그 | 0.00 |

발전 과정은 `notebooks/07_v12_residual_refinement.ipynb`에 기록하며, 최종 단일 제출은 `submissions/submission_issue22_v12_residual_refined.zip`이다.

## ⚖️ V13 · 평균 보존 R/F 리그 간격 보정

2023년 실제 R−F 성공률 격차 `0.03021`을 독립 기준으로 사용하고, V12의 2024 예측 격차 `0.01458`과의 차이를 75%만 반영한다. 2024 리그 비중에서 전체 예측 평균이 움직이지 않도록 R에는 `+0.00139`, F에는 `-0.01034`의 고정 확률 보정을 적용한다.

- 2024 전체 Brier 변화: `-2.44×10⁻⁵`
- 점수 환산 기대 개선: 약 `+9.77점`
- 행 단위 paired t: `3.26`
- 평가 행 집계 없이 각 행의 `game_type`과 학습 시 확정한 상수만 사용한다.

분석과 재현 코드는 `notebooks/08_v13_league_calibration.ipynb`, `scripts/issue23_league_calibration.py`에 기록한다. 이 효과는 2023·2024 두 시즌의 체제 안정성에 의존하므로 리더보드 제출 전 독립 ZIP 추론 검증을 거친다.

실제 Public 점수는 **988점**으로 V12의 995점보다 7점 하락했다. 2023·2024에서 안정적으로 보였던 R−F 실제 격차가 2025 모델 오차에 그대로 전이되지 않았고, 로컬 홀드아웃 예측 분포에서 계산한 리그별 상수가 새로운 시즌에는 과보정으로 작용했다. V13은 실패 실험으로 보존하되 제출 후보에서는 제외하며, 리그별 고정 보정은 재사용하지 않는다.

## 🧪 Issue 24 · V14 복구와 도전 모델 감사

988점 V13을 계속 수정하지 않고, 별도 실험에서 실전 **1012.83점**을 기록한 V14를 안전 기준으로 복구했다. V14는 CatBoost 6시드 평균에 멀티태스크 임베딩 신경망 5시드 평균을 25% 혼합한다. 복구 ZIP은 원본과 SHA-256 `a23977f...930a83`이 완전히 일치한다.

획기적 다양성을 노린 두 후보도 시험했지만 제출하지 않았다.

| 후보 | 2023 R | 2024 | 판정 |
|---|---:|---:|---|
| 선수 ID 없는 시간추세 선형 5% 혼합 | -17.2점 | +2.5점 | fold 반전·기각 |
| 선수 ID 없는 비선형 EB 20% 혼합 | -23.5점 | +14.1점 | fold 반전·기각 |

단일 2024 fold에서 큰 후보를 다시 제출하지 않는 것이 V13 실패의 직접적인 교훈이다. 후속 도전은 두 시간 fold 동시 개선 또는 실전 검증된 구조만 채택한다. 분석은 `notebooks/09_v14_recovery_and_challengers.ipynb`, 복구 검증은 `scripts/issue24_recover_v14.py`에 기록한다.

## 🧬 Issue 25 · V15 Factorization Machine

V14의 CatBoost·신경망과 다른 귀납편향을 추가하기 위해 범주형 one-hot과 핵심 수치형 24개 사이의 2차 상호작용을 rank 8 Factorization Machine으로 학습했다. 전체 학습은 147만 행, 1,688개 sparse 피처, 2 epoch이며 기존 V14 모델과 보정값은 변경하지 않는다.

F리그는 2024 검증에서 분포 반전이 확인되어 V14 예측을 완전히 보존하고, FM은 `game_type=R` 행에만 적용한다.

| V14의 CatBoost 단독 기준 대비 | 10% 혼합 | 20% 혼합 |
|---|---:|---:|
| 2023 R 점수 변화 | +16.81 | +29.41 |
| 2024 R 점수 변화 | +7.40 | +9.94 |
| 2024 전체 점수 변화 | +6.53 | +8.77 |
| F리그 예측 변화 | 0 | 0 |

검증 기준이 V14 전체 앙상블이 아니라 V14와 동일 피처의 **CatBoost 단독**이라는 점이 핵심 제한이다. 기존 NN과 FM의 이득이 일부 겹칠 수 있으므로 첫 제출은 10% 안전형을 권장하고, 20%는 공개 점수 확인 후 쓰는 도전형으로 둔다. 두 ZIP 모두 5행 독립 실행, 역순 행 독립성(최대 차이 0), F리그 V14 동일성(최대 차이 0)을 통과했다.

재현 코드는 `scripts/issue25_factorization_challenger.py`, 전체 학습은 `scripts/issue25_train_factorization_final.py`, ZIP 생성은 `scripts/issue25_build_factorization_submission.py`, 분석은 `notebooks/10_v15_factorization_challenger.ipynb`에 기록한다.

Public 결과에서 FM 20%는 **950점대**로 하락했다. 검증 기준이 CatBoost 단독이어서 V14의 NN과 중복되는 이득을 과대평가한 것이 주원인이다. V15는 실패 실험으로 보존하고 제출 후보에서 제외한다.

## 🧠 Issue 26 · V16 정규화 신경망

[딥러닝 모델 성능 개선 가이드](https://facerain.github.io/improve-dl-performance/)의 bias/variance 진단, 정규화, 모델 선택, 하이퍼파라미터, 최적화, 스케줄러, 교차검증과 앙상블 항목을 이 문제에 맞게 검증했다.

- 6 epoch 과적합을 3 epoch 조기종료로 축소
- Adam을 AdamW + cosine scheduler로 교체
- 선수 임베딩 16→8차원, embedding dropout 0.15, MLP dropout 0.30
- weight decay `2e-4`, numeric noise `0.015`, gradient clipping 적용
- 최근 1/3/5경기 가속도, 시즌내 신뢰도, 투수-타자 폼 차이, 카운트·LI 교차 피처 13개 추가
- 시드 5개 확률 평균과 V14 CatBoost 75% + V16 NN 25% 유지

| 검증 구간 | V16 NN 25%의 CatBoost 대비 변화 |
|---|---:|
| 2024 전체 | +0.2 |
| 2023 R | +55.4 |
| 2024 7~10월 | +19.6 |
| 2023 7~10월 R | +2.1 |
| 평균 | **+19.3** |

팀·시즌 제약을 추가한 Trackman 익명 ID 매칭도 다시 만들었다. 기존 검증의 breaking 구종비 상관 `0.37`을 고신뢰 매칭에서 `0.85~0.90`으로 높였지만, 시간 fold 점수는 `+2.24`에 그쳐 최종 ZIP에는 넣지 않았다.

V16의 리더보드 기대치는 **1015~1025점(중앙 1019점)**이다. 1100점 이상이라고 주장할 검증 근거는 없으며, 1100에는 현재 V14 대비 약 +87점의 새로운 구조적 정보가 더 필요하다. 분석은 `notebooks/11_v16_regularized_nn.ipynb`에 기록한다.

사용자가 제공한 `까꿍.pdf`의 제안도 후속 실측과 대조했다. PDF 작성 뒤 확보된 리더보드 두 점으로 2025 실제 평균 `0.4880`, 최적 offset `-0.0762`가 역산됐고 V14의 `-0.07484`는 이미 근접한다. 따라서 PDF의 0.479/0.489 offset 프로빙은 반복하지 않는다. R/F 격차 보정은 V13으로 실제 제출했으나 큰 폭으로 하락했고, recency weighting도 2023/2024 fold 부호가 갈려 제외했다. 반면 4-fold 고정, 행 독립 보정, `p_in_success` 신뢰도 활용과 Trackman 팀·시즌 매칭 재감사는 V16에 반영했다.

V16의 실제 점수는 `989.8607034426`으로 확인됐다. V17은 사용자 제공 `submission7.zip`과 SHA-256이 동일한 V11(`995.070568569`)로 기준을 되돌리고, PDF의 2단계 교정·선형 혼합·platoon·표본 신뢰도 제안을 강정규화 Ridge 잔차 보정으로 통합한다. 세부 채택/제외 근거는 `docs/issue27_v17_pdf_audit.md`에 기록한다.

V18은 CatBoost ordered boosting, deep ensembles, TabM의 parameter-efficient ensembling, tabular tree/DL benchmark를 검토해 V14의 6 CatBoost + 5 NN을 보존하고 시간 OOF residual expert를 추가한다. 2023→2024 blind 검증에서 alpha 0.25가 V14 CatBoost component 대비 약 `+25.2`점 개선됐다. 추천/공격형 제출은 각각 alpha `0.25`/`0.50`이며 세부 근거는 `docs/issue28_v18_paper_ensemble.md`에 기록한다.

V19는 V18에 OOF residual 계층형 platoon lookup을 추가한다. 투수×타자손, 투수×base, 팀×손, 손×count 계층을 Bayesian shrinkage하고 표본 100개 미만 셀은 무시한다. 2024 blind audit에서 lookup 단독 추가 이득은 약 `+7.65`점이었다. 세부 내용은 `docs/issue29_v19_mixture_lookup.md`에 기록한다.

V19 실제 리더보드 점수는 **1026점**이다. 직전 최고로 확인된 submission7/V11의 `995.070568569`보다 약 `+30.93`점, V16의 `989.8607034426`보다 약 `+36.14`점 높다. 시간 OOF residual expert와 계층형 residual lookup을 기존 강한 CatBoost+NN 앙상블에 추가하는 방향이 실제 2025 데이터에도 전이됨을 확인했다.

V20은 1026점 V19를 고정하고 residual CatBoost와 계층형 lookup의 가중치 및 적용 월을 2024 blind fold에서 공동 탐색했다. V19 설정의 로컬 이득 `+30.9253`이 실제 V11 대비 상승 `+30.93`과 거의 일치했으며, 추천형(`residual 0.45`, `lookup 0.15`, 7월 cutoff)은 로컬 이득을 `+42.0517`로 높였다. 단순 외삽 예상은 약 **1037점**이다. LightGBM, 신규 residual CatBoost, TabR식 k-NN retrieval, 더 세밀한 subgroup lookup은 추가 이득이 작거나 기존 expert와 중복되어 제외했다. 추천형과 도전형의 차이, 논문 조사 및 1100점 목표의 한계는 `docs/issue30_v20_research.md`에 기록한다.

## 📈 노트북 그래프 해석

종합 비교 그래프는 위에 바로 표시하고, 세부 그래프는 필요한 내용만 펼쳐 본다.

<details>
<summary><strong>📉 Logistic Regression 예측 확률 분포</strong></summary>

![Logistic Regression 예측 확률 분포](docs/images/v0-logistic-prediction-distribution.png)

- 파란 막대는 2024년 각 투구의 예측 확률 분포이다.
- 주황색 점선은 2019~2023년 평균을 사용한 상수 예측이다.
- 빨간색 점선은 2024년 실제 성공률이다.
- Logistic Regression의 중심이 실제 성공률에 가까워지면서 상수 모델의 과대 예측을 줄인다.

</details>

<details>
<summary><strong>🎯 예측 10분위별 실제 성공률 추종</strong></summary>

![예측 10분위별 실제 성공률](docs/images/v0-logistic-decile-calibration.png)

- D1은 가장 낮은 확률을 예측한 10%, D10은 가장 높은 확률을 예측한 10%이다.
- 파란 예측선과 빨간 실제선이 가까울수록 확률 보정이 잘 된 상태이다.
- 실제 성공률이 D1에서 D9까지 대체로 올라가므로 모델의 순위 정보가 존재한다.
- D10은 예측 `0.578489`, 실제 `0.504793`으로 높은 확률을 약 `0.073697` 과대 예측한다.

</details>

<details>
<summary><strong>📊 상수 모델과 Logistic Regression 지표 비교</strong></summary>

![상수 모델과 Logistic Regression 지표 비교](docs/images/v0-constant-logistic-metrics.png)

- Brier Score와 Log Loss는 낮을수록 좋다.
- ROC-AUC는 높을수록 좋다.
- Logistic Regression이 세 지표에서 모두 상수 모델보다 좋아 V0-1 기준선으로 사용할 가치가 있다.

</details>

<details>
<summary><strong>🆔 선수 ID 포함 여부 · 성능 지표</strong></summary>

![선수 ID 포함 여부 성능 비교](docs/images/v0-player-id-metrics.png)

- 선수 ID 제외 모델이 Brier Score와 Log Loss에서 가장 낮다.
- 선수 ID 제외 모델이 ROC-AUC에서도 가장 높다.
- 선수 ID 추가가 2024년 일반화 성능을 높이지 못한다.

</details>

<details>
<summary><strong>🆔 선수 ID 포함 여부 · 예측 분포</strong></summary>

![선수 ID 포함 여부 예측 분포](docs/images/v0-player-id-distribution.png)

- ID 포함 모델은 ID 제외 모델보다 확률을 더 넓게 분산한다.
- 평균 예측이 실제 평균에 가깝더라도 각 투구의 정답을 잘 맞혔다는 의미는 아니다.
- 더 넓은 확률 차이가 Brier Score 개선으로 이어지지 않으므로 불필요한 확신이 추가됐다고 판단한다.

</details>

<details>
<summary><strong>⏱️ 선수 ID 추가 비용</strong></summary>

![선수 ID 추가 비용](docs/images/v0-player-id-cost.png)

- 왼쪽은 최종 피처 수, 오른쪽은 현재 실행의 학습 시간을 나타낸다.
- 선수 ID를 One-Hot Encoding하면서 피처 수와 계산량이 크게 증가한다.
- 실행 시간은 환경에 따라 달라지지만 비용 증가 방향은 분명하다.

</details>

<details>
<summary><strong>🧭 선수 ID 포함 여부 · 10분위 Calibration</strong></summary>

![선수 ID 포함 여부 Calibration](docs/images/v0-player-id-calibration.png)

- 왼쪽은 선수 ID 제외 모델, 오른쪽은 선수 ID 포함 모델이다.
- 예측선과 실제선의 간격으로 확률의 과대·과소 추정을 확인한다.
- 선수 ID 포함 모델도 실제 성공률을 더 안정적으로 따라가지 못하므로 최종 선택에서 제외한다.

</details>

<details>
<summary><strong>📦 V0 test 예측 결과</strong></summary>

![V0 test 예측 결과](docs/images/v0-test-predictions.png)

- 각 막대는 test의 `row_id`별 제구 성공 확률이다.
- 주황색 점선은 2019~2023년 평균 성공률 기준이다.
- 모델이 각 투구 상황을 반영하여 기준 확률을 올리거나 내린 결과를 확인한다.
- test가 5행뿐이므로 모델 성능이나 2025년 전체 분포를 판단하는 그래프로 사용하지 않는다.

</details>

## ▶️ 실행 방법

<details>
<summary><strong>환경 설정과 실행 순서</strong></summary>

### 패키지 설치

```bash
python -m pip install -r requirements.txt
```

### 현재까지의 노트북 실행 순서

1. `notebooks/00_data_and_eda.ipynb`를 실행한다.
2. `notebooks/01_v0_baseline.ipynb`를 실행한다.
3. `notebooks/01_v0_logistic_regression.ipynb`를 실행한다.
4. `notebooks/02_v1_feature_model.ipynb`를 실행한다.
5. `notebooks/03_v2_optuna.ipynb`에서 스모크 결과와 정식 실행 방법을 확인한다.
6. `notebooks/04_v3_ensemble_calibration.ipynb`에서 이슈 6 비교와 선택 근거를 확인한다.

### 자동 테스트

```bash
python -m pytest -q
```

현재 결과는 `71 passed`이며, `numexpr`·`bottleneck` 관련 경고는 Pandas 권장 버전 안내이다.

</details>

## 🛡️ 공통 개발 원칙

<details>
<summary><strong>앞으로 모든 이슈에서 지킬 규칙</strong></summary>

- 2024년은 최종 로컬 홀드아웃으로 유지한다.
- 검증 시즌보다 미래인 데이터를 학습에 사용하지 않는다.
- `row_id`와 `control_success`를 모델 입력에서 제외한다.
- test 행끼리 만든 집계나 rolling 통계를 피처로 사용하지 않는다.
- 모델과 피처를 동시에 여러 개 바꾸지 않고 한 번에 하나의 가설을 검증한다.
- 모든 모델을 같은 평가 함수와 시간 분할로 비교한다.
- 결과를 `outputs/experiments.csv`에 기록한다.
- 제출값은 0·1 분류 결과가 아니라 0~1 사이의 확률로 생성한다.
- 제출 전에 행 수, ID 순서, 중복, 결측치와 확률 범위를 검사한다.

</details>

더 자세한 버전별 계획과 통과 기준은 [PROJECT_PLAN.md](PROJECT_PLAN.md)에서 확인한다.
