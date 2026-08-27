"""시간 분리된 Linear SVM과 V9의 상보성을 빠르게 확인한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.issue17_v9_reproduction import CONTEXT_FEATURE_COLUMNS, sample_for_mode  # noqa: E402
from src.utils import ID_COL, TARGET_COL, brier_score, find_data_dir, load_competition_data  # noqa: E402
from src.v9_features import V9_CATEGORICAL_COLUMNS, add_v9_context_features  # noqa: E402


RESULT_PATH = PROJECT_ROOT / "outputs" / "issue19_svm_pilot.json"


def main():
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    base_columns = [column for column in test.columns if column != ID_COL]
    columns = [*base_columns, *CONTEXT_FEATURE_COLUMNS]
    categorical = [column for column in V9_CATEGORICAL_COLUMNS if column in columns]
    numeric = [column for column in columns if column not in categorical]

    fit_raw = sample_for_mode(train[train["season"] <= 2022], "smoke", rows_per_season=50000)
    calibration_raw = sample_for_mode(
        train[train["season"] == 2023], "smoke", rows_per_season=50000
    )
    valid_raw = train[train["season"] == 2024].copy()
    fit = add_v9_context_features(fit_raw)
    calibration = add_v9_context_features(calibration_raw)
    valid = add_v9_context_features(valid_raw)

    for frame in (fit, calibration, valid):
        for column in categorical:
            frame[column] = frame[column].astype(str).fillna("-1")

    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                categorical,
            ),
        ]
    )
    svm = make_pipeline(
        preprocess,
        SGDClassifier(
            loss="hinge",
            alpha=3e-5,
            max_iter=100,
            tol=1e-4,
            average=True,
            random_state=42,
            n_jobs=6,
        ),
    )
    svm.fit(fit[columns], fit[TARGET_COL])
    calibration_score = svm.decision_function(calibration[columns]).reshape(-1, 1)
    platt = LogisticRegression(C=0.1, max_iter=500).fit(
        calibration_score, calibration[TARGET_COL]
    )
    svm_probability = platt.predict_proba(
        svm.decision_function(valid[columns]).reshape(-1, 1)
    )[:, 1]

    v9 = pd.read_csv(PROJECT_ROOT / "outputs" / "issue17_v9_validation_predictions.csv")
    v9 = valid[[ID_COL, TARGET_COL, "game_month"]].merge(
        v9[[ID_COL, "trend_calibrated_probability"]],
        on=ID_COL,
        validate="one_to_one",
    )
    if not np.array_equal(v9[ID_COL].to_numpy(), valid[ID_COL].to_numpy()):
        raise ValueError("V9와 SVM 검증 행 순서가 다릅니다.")
    y = v9[TARGET_COL].to_numpy()
    v9_probability = v9["trend_calibrated_probability"].to_numpy()
    candidates = []
    for weight in (0.0, 0.02, 0.05, 0.10, 0.20, 1.0):
        probability = (1.0 - weight) * v9_probability + weight * svm_probability
        late = v9["game_month"].to_numpy() >= 9
        candidates.append(
            {
                "svm_weight": weight,
                "full_brier": brier_score(y, probability),
                "full_delta_x100k": (brier_score(y, probability) - brier_score(y, v9_probability)) * 100000.0,
                "late_brier": brier_score(y[late], probability[late]),
                "late_delta_x100k": (brier_score(y[late], probability[late]) - brier_score(y[late], v9_probability[late])) * 100000.0,
            }
        )
    result = {
        "fit_rows": len(fit),
        "calibration_rows": len(calibration),
        "validation_rows": len(valid),
        "svm_probability_mean": float(svm_probability.mean()),
        "svm_probability_std": float(svm_probability.std()),
        "svm_v9_correlation": float(np.corrcoef(svm_probability, v9_probability)[0, 1]),
        "candidates": candidates,
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
