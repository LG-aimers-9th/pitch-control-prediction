"""데이터 로드와 기본 검증 함수."""

from pathlib import Path

import pandas as pd


ID_COL = "row_id"
TARGET_COL = "control_success"


def find_data_dir(project_root):
    """현재 배치와 open.zip 원형 배치를 모두 지원한다."""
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


def time_holdout_split(train, valid_season=2024):
    train_part = train.loc[train["season"] < valid_season].copy()
    valid_part = train.loc[train["season"] == valid_season].copy()
    if train_part.empty or valid_part.empty:
        raise ValueError("시간 분할 결과가 비어 있습니다.")
    return train_part, valid_part
