import json
import os

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd


ID_COL = "row_id"
TARGET_COL = "control_success"


# 평가 데이터와 제출 양식의 행·ID 정합성 검사
def load_evaluation_data(test_path, sample_path):
    """평가 test와 sample submission을 읽고 공식 행 순서를 검증한다."""
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    submission = pd.read_csv(sample_path, encoding="utf-8-sig")
    if ID_COL not in test.columns:
        raise ValueError("test 데이터에 row_id가 없다.")
    if submission.columns.tolist() != [ID_COL, TARGET_COL]:
        raise ValueError("제출 컬럼은 row_id, control_success 순서여야 한다.")
    if len(test) != len(submission):
        raise ValueError("test와 제출 양식의 행 수가 다르다.")
    if test[ID_COL].tolist() != submission[ID_COL].tolist():
        raise ValueError("test와 제출 양식의 row_id 순서가 다르다.")
    return test, submission


# 모델 클래스 목록에서 정답 1 확률 선택
def positive_class_probability(model, features):
    """classes_에서 정답 1의 위치를 찾아 잘못된 확률 열 선택을 방지한다."""
    classes = np.asarray(model.classes_)
    positions = np.flatnonzero(classes == 1)
    if positions.size != 1:
        raise ValueError("모델 클래스에 정답 1이 정확히 하나 있어야 한다.")
    return np.asarray(model.predict_proba(features))[:, int(positions[0])]


# 선택 확률의 logit 절편 보정
def apply_logit_intercept(probability, intercept):
    """확률 순위를 유지하면서 2024 검증에서 확인한 평균 편향을 보정한다."""
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped)) + float(intercept)
    return 1 / (1 + np.exp(-logits))


# 선택된 CatBoost 추론과 공식 제출 저장
def main():
    """실제 245,789행 평가 데이터를 독립 확률로 추론해 submission.csv를 만든다."""
    model_dir = "./model"
    test_path = "./data/test.csv"
    sample_path = "./data/sample_submission.csv"
    output_path = "./output/submission.csv"

    # 입력 컬럼·가중치·확률 보정 메타데이터 로딩
    with open(os.path.join(model_dir, "metadata.json"), encoding="utf-8") as file:
        metadata = json.load(file)
    weights = metadata["weights"]

    # 검증에서 선택된 배포 모델 구성 확인
    unsupported = {
        name: weight
        for name, weight in weights.items()
        if name != "catboost" and float(weight) > 1e-8
    }
    if unsupported:
        raise ValueError(f"현재 패키지에 포함되지 않은 양의 가중치 모델: {unsupported}")
    if float(weights.get("catboost", 0.0)) <= 1e-8:
        raise ValueError("CatBoost 선택 가중치는 0보다 커야 한다.")

    # 평가 행과 학습 피처의 이름·순서 검사
    test, submission = load_evaluation_data(test_path, sample_path)
    missing = [column for column in metadata["feature_columns"] if column not in test]
    if missing:
        raise ValueError(f"평가 데이터에 학습 피처가 없다: {missing}")
    features = test.loc[:, metadata["feature_columns"]]

    # 정답 클래스 1의 CatBoost 확률 생성
    catboost = CatBoostClassifier()
    catboost.load_model(os.path.join(model_dir, "catboost.cbm"))
    probability = positive_class_probability(catboost, features)

    # 검증에서 선택한 전체 확률 수준 편향 보정
    probability = apply_logit_intercept(probability, metadata["logit_intercept"])
    if len(probability) != len(test):
        raise ValueError("예측 확률과 test 행 수가 다르다.")
    if not np.isfinite(probability).all():
        raise ValueError("예측 확률에 NaN 또는 무한대가 있다.")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("예측 확률이 0~1 범위를 벗어났다.")

    # 원본 sample row_id 순서를 유지한 최종 제출 저장
    submission[TARGET_COL] = probability
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission.to_csv(output_path, index=False, encoding="utf-8")
    print(f"제출 저장 완료: {output_path}")
    print(f"제출 행 수: {len(submission):,}")
    print(f"예측 평균·표준편차: {probability.mean():.6f}, {probability.std():.6f}")
    print(f"예측 범위: {probability.min():.6f} ~ {probability.max():.6f}")


if __name__ == "__main__":
    main()
