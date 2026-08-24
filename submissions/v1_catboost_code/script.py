import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


ID_COL = "row_id"
TARGET_COL = "control_success"


# 평가 서버의 test와 제출 양식 로딩
def load_evaluation_data(test_path, sample_submission_path):
    """평가 데이터와 제출 양식을 읽고 기본 구조를 검사한다."""
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    sample_submission = pd.read_csv(
        sample_submission_path,
        encoding="utf-8-sig",
    )

    if ID_COL not in test.columns:
        raise ValueError(f"test 데이터에 {ID_COL} 컬럼이 없다.")
    if sample_submission.columns.tolist() != [ID_COL, TARGET_COL]:
        raise ValueError(
            "sample_submission 컬럼은 row_id, control_success 순서여야 한다."
        )
    if len(test) != len(sample_submission):
        raise ValueError("test와 sample_submission의 행 수가 다르다.")
    if test[ID_COL].tolist() != sample_submission[ID_COL].tolist():
        raise ValueError("test와 sample_submission의 row_id 순서가 다르다.")

    return test, sample_submission


# 학습 때와 동일한 V1 원본 피처 입력 생성
def build_v1_features(test, expected_columns):
    """test에서 row_id를 제외하고 학습 피처 순서를 재현한다."""
    features = test.drop(columns=[ID_COL])
    missing_columns = [
        column for column in expected_columns if column not in features.columns
    ]
    extra_columns = [
        column for column in features.columns if column not in expected_columns
    ]

    if missing_columns or extra_columns:
        raise ValueError(
            "학습과 평가 피처가 다르다. "
            f"누락={missing_columns}, 추가={extra_columns}"
        )

    return features.loc[:, expected_columns]


# 제구 성공 확률과 제출 데이터 검증
def validate_predictions(predictions, expected_length):
    """예측 확률의 길이·유한성·범위를 검사한다."""
    probabilities = np.asarray(predictions, dtype=float)
    if probabilities.ndim != 1:
        raise ValueError("예측 확률은 1차원이어야 한다.")
    if len(probabilities) != expected_length:
        raise ValueError("예측 확률과 test의 행 수가 다르다.")
    if not np.isfinite(probabilities).all():
        raise ValueError("예측 확률에 NaN 또는 무한대가 있다.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("예측 확률은 0 이상 1 이하여야 한다.")
    return probabilities


# 평가 서버 경로를 사용하는 V1 CatBoost 추론과 제출 저장
def main():
    """저장 모델로 실제 평가 데이터를 예측하고 submission.csv를 생성한다."""
    data_dir = "./data"
    model_path = "./model/v1_catboost.cbm"
    output_path = "./output/submission.csv"
    test_path = os.path.join(data_dir, "test.csv")
    sample_submission_path = os.path.join(
        data_dir,
        "sample_submission.csv",
    )

    # 사전 학습한 V1 CatBoost 모델 로딩
    print("V1 CatBoost 모델 로딩")
    model = CatBoostClassifier()
    model.load_model(model_path)

    # 실제 평가 데이터와 제출 양식 로딩
    print("평가 데이터 로딩")
    test, submission = load_evaluation_data(
        test_path,
        sample_submission_path,
    )

    # 모델에 저장된 학습 피처 이름과 순서를 사용한 입력 생성
    print("V1 원본 피처 생성")
    features = build_v1_features(test, model.feature_names_)

    # 각 평가 행을 독립적으로 사용한 제구 성공 확률 추론
    print("제구 성공 확률 추론")
    predictions = model.predict_proba(features)[:, 1]
    predictions = validate_predictions(predictions, len(test))

    # 평가 서버가 요구하는 경로와 형식의 제출 파일 저장
    submission[TARGET_COL] = predictions
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission.to_csv(output_path, index=False, encoding="utf-8")

    print(f"제출 파일 저장 완료: {output_path}")
    print(f"제출 행 수: {len(submission):,}")
    print(
        "예측 확률 범위: "
        f"{predictions.min():.6f} ~ {predictions.max():.6f}"
    )


if __name__ == "__main__":
    main()
