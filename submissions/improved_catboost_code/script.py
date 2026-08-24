import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


ID_COL = "row_id"
TARGET_COL = "control_success"


# 평가 서버 데이터와 제출 양식 로딩
def load_evaluation_data(test_path, sample_submission_path):
    """평가 데이터와 제출 양식을 읽고 행 수와 ID 순서를 검사한다."""
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    submission = pd.read_csv(sample_submission_path, encoding="utf-8-sig")
    if ID_COL not in test.columns:
        raise ValueError("test 데이터에 row_id 컬럼이 없다.")
    if submission.columns.tolist() != [ID_COL, TARGET_COL]:
        raise ValueError("제출 컬럼은 row_id, control_success 순서여야 한다.")
    if len(test) != len(submission):
        raise ValueError("test와 제출 양식의 행 수가 다르다.")
    if test[ID_COL].tolist() != submission[ID_COL].tolist():
        raise ValueError("test와 제출 양식의 row_id 순서가 다르다.")
    return test, submission


# 저장 메타데이터와 동일한 최종 피처 입력 생성
def build_model_features(test, expected_columns):
    """평가 데이터에서 모델이 학습한 피처만 같은 순서로 선택한다."""
    missing = [column for column in expected_columns if column not in test.columns]
    if missing:
        raise ValueError(f"평가 데이터에 학습 피처가 누락됐다: {missing}")
    return test.loc[:, expected_columns]


# 원본 모델 확률의 기준 확률 방향 축소
def shrink_predictions(predictions, base_probability, alpha):
    """메타데이터에 저장된 alpha를 사용하여 과신을 줄인다."""
    probability = np.asarray(predictions, dtype=float)
    calibrated = base_probability + alpha * (probability - base_probability)
    if not np.isfinite(calibrated).all():
        raise ValueError("보정 확률에 NaN 또는 무한대가 있다.")
    if ((calibrated < 0) | (calibrated > 1)).any():
        raise ValueError("보정 확률이 0~1 범위를 벗어났다.")
    return calibrated


# 개선 CatBoost 모델 로딩·추론·제출 저장
def main():
    """실제 평가 데이터의 제구 성공 확률을 output/submission.csv에 저장한다."""
    model_path = "./model/improved_catboost.cbm"
    metadata_path = "./model/metadata.json"
    test_path = "./data/test.csv"
    sample_path = "./data/sample_submission.csv"
    output_path = "./output/submission.csv"

    # 모델과 학습 설정 메타데이터 로딩
    model = CatBoostClassifier()
    model.load_model(model_path)
    with open(metadata_path, encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    # 실제 평가 데이터와 모델 입력 생성
    test, submission = load_evaluation_data(test_path, sample_path)
    features = build_model_features(test, metadata["feature_columns"])

    # 행별 독립 예측과 최근 시즌 기반 확률 축소
    raw_probability = model.predict_proba(features)[:, 1]
    final_probability = shrink_predictions(
        raw_probability,
        float(metadata["base_probability"]),
        float(metadata["alpha"]),
    )

    # 데이콘 필수 출력 경로의 제출 파일 저장
    submission[TARGET_COL] = final_probability
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission.to_csv(output_path, index=False, encoding="utf-8")
    print(f"개선 제출 저장 완료: {output_path}")
    print(f"제출 행 수: {len(submission):,}")
    print(
        f"예측 확률 범위: {final_probability.min():.6f} ~ "
        f"{final_probability.max():.6f}"
    )


if __name__ == "__main__":
    main()
