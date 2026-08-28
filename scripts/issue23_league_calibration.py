"""V12의 전체 평균을 유지하면서 R-F 리그 간격만 축소 보정한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.league_calibration import (  # noqa: E402
    apply_fixed_league_shifts,
    mean_preserving_league_shifts,
)
from src.utils import TARGET_COL, brier_score  # noqa: E402


TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
OOF_PATH = PROJECT_ROOT / "outputs" / "issue21_v11_baseline_oof.csv"
V12_PATH = PROJECT_ROOT / "outputs" / "issue22_residual_predictions.csv"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue23_league_calibration.json"
PREDICTION_PATH = PROJECT_ROOT / "outputs" / "issue23_league_predictions.csv"
SHRINKAGE = 0.75


def paired_improvement(y_true, before, after):
    """행별 Brier 개선의 평균, 표준오차와 t 통계량을 반환한다."""
    y_true = np.asarray(y_true, dtype=float)
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    gain = (y_true - before) ** 2 - (y_true - after) ** 2
    standard_error = float(gain.std(ddof=1) / np.sqrt(gain.size))
    return {
        "gain_x100k": float(gain.mean() * 100000.0),
        "standard_error_x100k": standard_error * 100000.0,
        "t_statistic": float(gain.mean() / standard_error),
        "ci95_x100k": [
            float((gain.mean() - 1.96 * standard_error) * 100000.0),
            float((gain.mean() + 1.96 * standard_error) * 100000.0),
        ],
    }


def build_validation_frame():
    train = pd.read_csv(
        TRAIN_PATH,
        encoding="utf-8-sig",
        usecols=["row_id", "season", "game_type", TARGET_COL],
    )
    oof = pd.read_csv(OOF_PATH)
    frame = train.merge(oof, on=["row_id", TARGET_COL], validate="one_to_one")
    validation = frame[frame["fold"] == "2024_full"].copy()
    v12 = pd.read_csv(V12_PATH, usecols=["row_id", "corrected_probability"])
    validation = validation.merge(v12, on="row_id", how="left", validate="one_to_one")
    validation["v12_probability"] = validation["corrected_probability"].fillna(
        validation["baseline_probability"]
    )
    calibration = frame[frame["fold"] == "2023_full"].copy()
    return calibration, validation


def main():
    calibration, validation = build_validation_frame()
    actual_rate = calibration.groupby("game_type")[TARGET_COL].mean()
    observed_gap = float(actual_rate["R"] - actual_rate["F"])
    predicted_rate = validation.groupby("game_type")["v12_probability"].mean()
    predicted_gap = float(predicted_rate["R"] - predicted_rate["F"])
    futures_share = float((validation["game_type"] == "F").mean())
    regular_shift, futures_shift = mean_preserving_league_shifts(
        observed_gap,
        predicted_gap,
        futures_share,
        shrinkage=SHRINKAGE,
    )
    corrected = apply_fixed_league_shifts(
        validation["v12_probability"],
        validation["game_type"],
        regular_shift,
        futures_shift,
    )
    baseline_brier = brier_score(validation[TARGET_COL], validation["v12_probability"])
    corrected_brier = brier_score(validation[TARGET_COL], corrected)
    stats = paired_improvement(
        validation[TARGET_COL], validation["v12_probability"], corrected
    )
    payload = {
        "baseline": "V12 residual refinement",
        "calibration_source": "2023 observed R-F gap",
        "validation": "2024 full",
        "shrinkage": SHRINKAGE,
        "observed_gap_2023": observed_gap,
        "predicted_gap_2024_v12": predicted_gap,
        "reference_futures_share": futures_share,
        "regular_shift": regular_shift,
        "futures_shift": futures_shift,
        "baseline_brier": baseline_brier,
        "corrected_brier": corrected_brier,
        "brier_delta_x100k": float((corrected_brier - baseline_brier) * 100000.0),
        "approx_public_score_gain": float((baseline_brier - corrected_brier) * 400000.0),
        "paired": stats,
        "row_independent": True,
    }
    result = validation[["row_id", TARGET_COL, "game_type", "v12_probability"]].copy()
    result["league_calibrated_probability"] = corrected
    result.to_csv(PREDICTION_PATH, index=False, encoding="utf-8-sig")
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
