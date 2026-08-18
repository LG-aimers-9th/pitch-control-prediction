# LG Aimers 9기 — 투구 제구 성공 확률 예측

2019~2024년 투구 데이터로 2025년 각 투구의 `control_success=1` 확률을 예측합니다.

## 실행 순서

1. `00_data_and_eda.ipynb` — 데이터 검증·EDA·검증 방식 확정
2. `01_v0_baseline.ipynb` — V0 상수 모델·Logistic Regression
3. `02_v1_feature_model.ipynb` — V1 CatBoost·V2 피처 개선
4. `03_v2_optuna.ipynb` — V3 Optuna CatBoost·V4 Optuna LightGBM
5. `04_v3_ensemble_calibration.ipynb` — V5 앙상블·V6 확률 보정
6. `05_final_submission.ipynb` — 최종 버전 전체 학습·제출

자세한 개발 계획과 버전별 통과 기준은 [PROJECT_PLAN.md](PROJECT_PLAN.md)에 있습니다.

## 핵심 원칙

- 2024년은 최종 로컬 홀드아웃으로 보존합니다.
- Optuna는 2021~2023년 expanding-window 검증으로 수행합니다.
- 테스트 행끼리 집계·rolling·target encoding을 만들지 않습니다.
- 모든 변경은 `outputs/experiments.csv`에 버전별로 기록합니다.
- 제출값은 0/1이 아니라 0~1 사이 확률입니다.
