"""데이터 로딩, 평가, 실험 기록과 제출 검증 공통 함수."""

from datetime import datetime
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

ID_COL = "row_id"
TARGET_COL = "control_success"
EXPERIMENT_COLUMNS = [
    "version", "experiment_name", "model", "feature_version", "validation",
    "parameters", "brier", "bss", "log_loss", "roc_auc", "fold_std",
    "training_seconds", "seed", "selected", "notes", "executed_at",
]


# Python과 NumPy의 난수 결과 재현 설정
def set_seed(seed=42):
    """Python과 NumPy에서 같은 난수 결과를 재현하도록 시드를 설정한다."""
    random.seed(seed)
    np.random.seed(seed)


# 필수 CSV 파일을 포함한 데이터 폴더 탐색
def find_data_dir(project_root):
    """프로젝트 주변에서 대회 CSV 세 개가 들어 있는 폴더를 찾는다.

    Raises:
        FileNotFoundError: 후보 폴더에서 필수 CSV 파일을 찾지 못한 경우.
    """
    project_root = Path(project_root)
    candidates = [project_root / "data", project_root / "open" / "data",
                  project_root.parent / "data", project_root.parent / "open" / "data"]
    required = {"train.csv", "test.csv", "sample_submission.csv"}
    for candidate in candidates:
        if candidate.is_dir() and required.issubset({path.name for path in candidate.iterdir()}):
            return candidate
    raise FileNotFoundError(f"데이터 폴더를 찾지 못했습니다: {candidates}")


# 학습·테스트·제출 예시 데이터 로딩
def load_competition_data(data_dir):
    """대회 CSV 세 개를 읽고 스키마를 검증하여 반환한다."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig")
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    sample = pd.read_csv(data_dir / "sample_submission.csv", encoding="utf-8-sig")
    validate_schema(train, test, sample)
    return train, test, sample


# 대회 데이터 컬럼과 식별자 순서 검증
def validate_schema(train, test, sample):
    """train, test, sample_submission의 컬럼과 ID 순서를 검증한다."""
    expected = [column for column in train.columns if column != TARGET_COL]
    if list(test.columns) != expected:
        raise ValueError("train과 test의 입력 컬럼 또는 순서가 일치하지 않습니다.")
    if list(sample.columns) != [ID_COL, TARGET_COL]:
        raise ValueError("sample_submission 컬럼이 올바르지 않습니다.")
    if not sample[ID_COL].equals(test[ID_COL]):
        raise ValueError("sample_submission과 test의 row_id 순서가 다릅니다.")
    return True


# 실제값과 예측 확률의 평가 가능 여부 검증
def validate_prediction_inputs(y_true, y_prob):
    """이진 실제값과 예측 확률의 차원·길이·유한성·값 범위를 검증한다."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.ndim != 1 or y_prob.ndim != 1:
        raise ValueError("실제값과 예측 확률은 1차원이어야 합니다.")
    if y_true.size == 0:
        raise ValueError("실제값과 예측 확률은 비어 있을 수 없습니다.")
    if y_true.size != y_prob.size:
        raise ValueError("실제값과 예측 확률의 길이가 같아야 합니다.")
    if not np.isfinite(y_true).all() or not np.isfinite(y_prob).all():
        raise ValueError("실제값과 예측 확률에 NaN 또는 무한대가 있습니다.")
    if not np.isin(y_true, [0.0, 1.0]).all():
        raise ValueError("실제값은 0 또는 1이어야 합니다.")
    if not np.all((0.0 <= y_prob) & (y_prob <= 1.0)):
        raise ValueError("예측 확률은 0~1 범위여야 합니다.")
    return True


# 예측 확률의 Brier Score 계산
def brier_score(y_true, y_prob):
    """예측 확률과 실제값의 평균 제곱 오차를 계산한다."""
    validate_prediction_inputs(y_true, y_prob)
    return float(np.mean((np.asarray(y_prob, dtype=float) - np.asarray(y_true, dtype=float)) ** 2))


# 기준 예측 대비 Brier Skill Score 계산
def brier_skill_score(y_true, y_prob):
    """전체 성공률 기준 예측 대비 Brier Skill Score를 계산한다.

    Raises:
        ValueError: 실제값이 단일 클래스라 기준 점수가 0인 경우.
    """
    validate_prediction_inputs(y_true, y_prob)
    reference_rate = float(np.mean(np.asarray(y_true, dtype=float)))
    reference_brier = reference_rate * (1.0 - reference_rate)
    if reference_brier == 0:
        raise ValueError("정답이 하나의 클래스뿐이라 기준 Brier Score가 0입니다.")
    score = 100000.0 * (1.0 - brier_score(y_true, y_prob) / reference_brier)
    return max(0.0, float(score))


# Brier·BSS·Log Loss·ROC-AUC 통합 계산
def evaluate_predictions(y_true, y_prob):
    """공통 모델 비교에 사용할 네 가지 이진분류 지표를 반환한다."""
    validate_prediction_inputs(y_true, y_prob)
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if np.unique(y_true).size < 2:
        raise ValueError("정답이 하나의 클래스뿐이라 BSS와 ROC-AUC를 계산할 수 없습니다.")
    return {"brier": brier_score(y_true, y_prob),
            "bss": brier_skill_score(y_true, y_prob),
            "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
            "roc_auc": float(roc_auc_score(y_true, y_prob))}


# Calibration Curve용 확률 구간 통계 생성
def make_calibration_table(y_true, y_prob, n_bins=10):
    """예측 확률을 동일 너비 구간으로 나누어 보정 상태 통계를 생성한다."""
    validate_prediction_inputs(y_true, y_prob)
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins는 1 이상의 정수여야 합니다.")
    frame = pd.DataFrame({"y_true": np.asarray(y_true, dtype=float),
                          "y_prob": np.asarray(y_prob, dtype=float)})
    frame["bin"] = pd.cut(frame["y_prob"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    result = (frame.groupby("bin", observed=False)
              .agg(count=("y_true", "size"),
                   mean_predicted_probability=("y_prob", "mean"),
                   observed_success_rate=("y_true", "mean"))
              .reset_index())
    result["bin"] = result["bin"].astype(str)
    return result


# Fold별 평가 결과의 평균과 표준편차 집계
def summarize_fold_scores(fold_scores):
    """동일 지표를 가진 Fold 결과와 지표별 평균·표준편차를 반환한다."""
    if not fold_scores:
        raise ValueError("Fold 점수 목록은 비어 있을 수 없습니다.")
    keys = set(fold_scores[0])
    if not keys or any(set(score) != keys for score in fold_scores):
        raise ValueError("모든 Fold 점수는 같은 지표를 포함해야 합니다.")
    values = pd.DataFrame(fold_scores, dtype=float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Fold 점수에는 유한한 숫자만 사용할 수 있습니다.")
    return {"folds": [dict(score) for score in fold_scores],
            "mean": {key: float(values[key].mean()) for key in values},
            "std": {key: float(values[key].std(ddof=0)) for key in values}}


# 실험 파라미터의 재현 가능한 JSON 변환
def serialize_parameters(parameters):
    """모델 파라미터를 키 순서가 고정된 JSON 문자열로 변환한다."""
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError("parameters는 딕셔너리여야 합니다.")
    try:
        return json.dumps(parameters, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError("parameters는 JSON으로 변환 가능한 값이어야 합니다.") from error


# 공통 스키마 기반 실험 결과 누적 기록
def record_experiment(output_path, **experiment):
    """한 건의 실험 결과를 기존 CSV의 마지막 행에 추가한다."""
    unknown = set(experiment) - set(EXPERIMENT_COLUMNS)
    if unknown:
        raise ValueError(f"알 수 없는 실험 기록 항목입니다: {sorted(unknown)}")
    required = ["version", "experiment_name", "model", "feature_version", "validation"]
    missing = [key for key in required if experiment.get(key) in (None, "")]
    if missing:
        raise ValueError(f"필수 실험 기록 항목이 없습니다: {missing}")
    row = {column: experiment.get(column) for column in EXPERIMENT_COLUMNS}
    row["parameters"] = serialize_parameters(experiment.get("parameters"))
    row["executed_at"] = experiment.get("executed_at") or datetime.now().astimezone().isoformat(timespec="seconds")
    row["selected"] = bool(experiment.get("selected", False))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row], columns=EXPERIMENT_COLUMNS)
    if output_path.exists():
        existing = pd.read_csv(output_path, encoding="utf-8-sig")
        if list(existing.columns) != EXPERIMENT_COLUMNS:
            raise ValueError("기존 실험 기록 CSV의 컬럼이 공통 스키마와 다릅니다.")
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_csv(output_path, index=False, encoding="utf-8-sig")
    return combined


# 제출 데이터의 컬럼·행·식별자·확률 검증
def validate_submission(submission, test):
    """제출 데이터프레임이 대회 형식과 확률 조건을 만족하는지 검증한다."""
    if list(submission.columns) != [ID_COL, TARGET_COL]:
        raise ValueError("제출 컬럼과 순서는 row_id, control_success여야 합니다.")
    if ID_COL not in test.columns:
        raise ValueError("test 데이터에 row_id 컬럼이 없습니다.")
    if len(submission) != len(test):
        raise ValueError("제출 데이터와 test 데이터의 행 수가 다릅니다.")
    if submission[ID_COL].isna().any() or submission[ID_COL].duplicated().any():
        raise ValueError("제출 row_id에 결측치 또는 중복 값이 있습니다.")
    if not submission[ID_COL].reset_index(drop=True).equals(test[ID_COL].reset_index(drop=True)):
        raise ValueError("제출 row_id 또는 순서가 test와 다릅니다.")
    try:
        probability = pd.to_numeric(submission[TARGET_COL], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("제출 확률은 숫자여야 합니다.") from error
    if not np.isfinite(probability).all():
        raise ValueError("제출 확률에 NaN 또는 무한대가 있습니다.")
    if not np.all((0 <= probability) & (probability <= 1)):
        raise ValueError("제출 확률은 0~1 범위여야 합니다.")
    return True


# 검증 완료 제출 CSV 저장
def save_submission(submission, test, output_path):
    """제출값 검증 이후 UTF-8 BOM 형식의 CSV 파일을 저장한다."""
    validate_submission(submission, test)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path
