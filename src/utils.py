"""데이터 로딩, 평가, 실험 기록과 제출 검증 공통 함수."""

from pathlib import Path
import random

import numpy as np
import pandas as pd


ID_COL = "row_id"
TARGET_COL = "control_success"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def find_data_dir(project_root):
    project_root = Path(project_root)
    candidates = [
        project_root / "data",
        project_root / "open" / "data",
        project_root.parent / "data",
        project_root.parent / "open" / "data",
    ]
    required = {"train.csv", "test.csv", "sample_submission.csv"}
    for candidate in candidates:
        if candidate.is_dir() and required.issubset({p.name for p in candidate.iterdir()}):
            return candidate
    raise FileNotFoundError(f"데이터 폴더를 찾지 못했습니다: {candidates}")


def load_competition_data(data_dir):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig")
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    sample = pd.read_csv(data_dir / "sample_submission.csv", encoding="utf-8-sig")
    validate_schema(train, test, sample)
    return train, test, sample


def validate_schema(train, test, sample):
    expected_test_columns = [c for c in train.columns if c != TARGET_COL]
    if list(test.columns) != expected_test_columns:
        raise ValueError("train과 test의 입력 컬럼 또는 순서가 일치하지 않습니다.")
    if list(sample.columns) != [ID_COL, TARGET_COL]:
        raise ValueError("sample_submission 컬럼이 올바르지 않습니다.")
    if not sample[ID_COL].equals(test[ID_COL]):
        raise ValueError("sample_submission과 test의 row_id 순서가 다릅니다.")


def brier_score(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return float(np.mean((y_prob - y_true) ** 2))


def brier_skill_score(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=float)
    reference_rate = float(np.mean(y_true))
    reference_brier = reference_rate * (1.0 - reference_rate)
    if reference_brier == 0:
        raise ValueError("정답이 하나의 클래스뿐이라 기준 Brier Score가 0입니다.")
    score = 100000.0 * (1.0 - brier_score(y_true, y_prob) / reference_brier)
    return max(0.0, float(score))


def validate_submission(submission, test):
    if list(submission.columns) != [ID_COL, TARGET_COL]:
        raise ValueError("제출 컬럼이 올바르지 않습니다.")
    if not submission[ID_COL].equals(test[ID_COL]):
        raise ValueError("제출 row_id 또는 순서가 test와 다릅니다.")
    prob = submission[TARGET_COL]
    if prob.isna().any() or not prob.between(0, 1).all():
        raise ValueError("제출 확률에 NaN 또는 0~1 범위 밖 값이 있습니다.")
    return True
