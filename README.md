# LG Aimers 9기 — 투구 제구 성공 확률 예측

2019~2024년 투구 데이터를 학습해 2025년 각 투구의 `control_success=1` 확률을 예측합니다.

## 프로젝트 구조

```text
.
├── ../data/                  # 상위 폴더의 대회 원본 CSV(수정 금지)
├── ../open/                  # 상위 폴더의 공식 설명서·베이스라인
├── notebooks/               # 순서대로 실행하는 실험 노트북
├── src/                     # 노트북에서 공통으로 사용하는 함수
├── configs/                 # 실험 설정
├── models/                  # 학습 모델(커밋 제외)
├── outputs/                 # 검증 결과·그래프·중간 산출물
├── submissions/             # DACON 제출 zip 및 기록
└── tests/                   # 공통 함수 테스트
```

## 노트북 실행 순서

1. `00_setup_and_data_check.ipynb`: 경로, 데이터 스키마, 대회 규칙 확인
2. `01_eda.ipynb`: 결측치, 타깃, 시즌별·상황별 분포 분석
3. `02_validation.ipynb`: 2019~2023 학습 / 2024 검증 체계 확정
4. `03_baseline.ipynb`: 기본 모델과 Brier Skill Score 측정
5. `04_feature_engineering.ipynb`: 누출 없는 파생 변수 실험
6. `05_model_experiments.ipynb`: 모델·하이퍼파라미터 비교
7. `06_ensemble_calibration.ipynb`: 앙상블 및 확률 보정
8. `07_train_full_and_package.ipynb`: 전체 재학습과 제출 패키징

## 핵심 규칙

- 평가 데이터 각 행은 독립적으로 예측합니다.
- 테스트 행끼리 집계, rolling, 빈도, target encoding을 만들지 않습니다.
- 제출값은 0/1이 아니라 0~1 사이의 확률입니다.
- 상위 `data/` 원본 CSV와 `open/` 공식 베이스라인은 수정하지 않습니다.
