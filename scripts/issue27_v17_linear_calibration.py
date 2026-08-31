"""V11(995.07) 위에 행 독립적·강정규화 선형 잔차 보정을 검증한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.issue21_oof_residual import add_baseline_features  # noqa: E402
from src.utils import ID_COL, TARGET_COL, brier_score, find_data_dir, load_competition_data  # noqa: E402


OOF_PATH = PROJECT_ROOT / "outputs" / "issue21_v11_baseline_oof.csv"
V11_PATH = PROJECT_ROOT / "outputs" / "issue21_residual_predictions.csv"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue27_v17_linear_calibration.json"

FEATURES = [
    "baseline_logit", "baseline_uncertainty",
    "asof_pitcher_success_rate", "asof_pitcher_middle_rate",
    "asof_pitcher_prev1_game_success_rate", "asof_pitcher_prev3_game_success_rate",
    "asof_pitcher_prev5_game_success_rate", "asof_batter_success_rate",
    "asof_batter_middle_rate", "asof_pitcher_fastball_rate",
    "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate",
    "log_pn", "log_bn", "form_1_vs_all", "form_3_vs_all", "form_5_vs_all",
    "pb_gap", "calib_hand_same", "full_count", "ahead", "scoring_pos", "game_month",
    "calib_pitcher_reliability", "calib_batter_reliability", "calib_log_pitchmix_n",
]
RIDGE_ALPHAS = (1_000.0, 10_000.0, 100_000.0, 1_000_000.0)
WEIGHTS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def add_calibration_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    rate_columns = [
        column for column in FEATURES
        if column.endswith("_rate") or "game_success_rate" in column
    ]
    for column in rate_columns:
        if column in result:
            result[column] = result[column].fillna(0.5)
    result["calib_hand_same"] = (
        result["pitcher_hand"].astype(int) == result["batter_hand"].astype(int)
    ).astype(float)
    result["calib_pitcher_reliability"] = (
        result["asof_pitcher_n"] / (result["asof_pitcher_n"] + 100.0)
    )
    result["calib_batter_reliability"] = (
        result["asof_batter_n"] / (result["asof_batter_n"] + 100.0)
    )
    result["calib_log_pitchmix_n"] = np.log1p(
        result["asof_pitcher_pitchmix_n"].clip(lower=0).fillna(0)
    )
    return result


def fit_ridge(train: pd.DataFrame, baseline_column: str, alpha: float):
    means = train[FEATURES].mean().fillna(0.0)
    scales = train[FEATURES].std().replace(0.0, 1.0).fillna(1.0)
    matrix = ((train[FEATURES].fillna(means) - means) / scales).to_numpy(float)
    residual = train[TARGET_COL].to_numpy(float) - train[baseline_column].to_numpy(float)
    residual -= residual.mean()
    model = Ridge(alpha=float(alpha), fit_intercept=False)
    model.fit(matrix, residual)
    return model, means, scales


def predict_ridge(frame, model, means, scales):
    matrix = ((frame[FEATURES].fillna(means) - means) / scales).to_numpy(float)
    return model.predict(matrix)


def delta_x100k(frame, baseline_column, correction, weight):
    baseline = frame[baseline_column].to_numpy(float)
    candidate = np.clip(baseline + float(weight) * correction, 0.001, 0.999)
    return 100000.0 * (
        brier_score(frame[TARGET_COL], candidate)
        - brier_score(frame[TARGET_COL], baseline)
    )


def main():
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    source_columns = [column for column in test.columns if column != ID_COL]
    oof = pd.read_csv(OOF_PATH)
    frame = train[[ID_COL, TARGET_COL, *source_columns]].merge(
        oof[[ID_COL, "fold", "baseline_probability"]], on=ID_COL, validate="one_to_one"
    )
    frame = add_calibration_features(add_baseline_features(frame))
    v11 = pd.read_csv(V11_PATH, usecols=[ID_COL, "corrected_probability"])
    frame = frame.merge(v11, on=ID_COL, how="left", validate="one_to_one")
    frame["v11_probability"] = frame["corrected_probability"].fillna(
        frame["baseline_probability"]
    )

    regular = frame[frame["game_type"] == 0].copy()
    season_2023 = regular[regular["fold"] == "2023_full"].copy()
    inner_train = season_2023[season_2023["game_month"] <= 6].copy()
    inner_valid = season_2023[season_2023["game_month"] >= 7].copy()
    outer_valid = regular[regular["fold"] == "2024_full"].copy()

    trials = []
    fitted = {}
    for alpha in RIDGE_ALPHAS:
        inner_model, inner_means, inner_scales = fit_ridge(
            inner_train, "baseline_probability", alpha
        )
        inner_correction = predict_ridge(inner_valid, inner_model, inner_means, inner_scales)
        outer_model, outer_means, outer_scales = fit_ridge(
            season_2023, "baseline_probability", alpha
        )
        outer_correction = predict_ridge(outer_valid, outer_model, outer_means, outer_scales)
        fitted[alpha] = (outer_model, outer_means, outer_scales)
        for weight in WEIGHTS:
            inner_delta = delta_x100k(
                inner_valid, "baseline_probability", inner_correction, weight
            )
            outer_delta = delta_x100k(
                outer_valid, "v11_probability", outer_correction, weight
            )
            trials.append({
                "ridge_alpha": alpha,
                "weight": weight,
                "inner_2023_delta_x100k": inner_delta,
                "outer_2024_v11_delta_x100k": outer_delta,
                # 배포 직전 연도(2024)를 우선하고 2023은 방향 안정성 제약으로 사용한다.
                "objective": outer_delta + 0.001 * inner_delta,
            })

    table = pd.DataFrame(trials).sort_values("objective").reset_index(drop=True)
    eligible = table[(table.inner_2023_delta_x100k < 0) & (table.outer_2024_v11_delta_x100k < 0)]
    best = (eligible.iloc[0] if len(eligible) else table.iloc[0]).to_dict()

    # 2025 추론용 계수는 가장 최근 2024의 V11 오차만으로 다시 적합한다.
    final_model, means, scales = fit_ridge(
        outer_valid, "v11_probability", best["ridge_alpha"]
    )
    payload = {
        "baseline": "submission_issue21_v11_oof_residual (LB 995.070568569)",
        "features": FEATURES,
        "means": {k: float(v) for k, v in means.items()},
        "scales": {k: float(v) for k, v in scales.items()},
        "coefficients": [float(v) for v in final_model.coef_],
        "weight": float(best["weight"]),
        "ridge_alpha": float(best["ridge_alpha"]),
        "best": best,
        "eligible_count": int(len(eligible)),
        "trials": table.to_dict(orient="records"),
        "row_independent": True,
        "notes": "PDF proposals audited; known-harmful league offset and unstable recency variants excluded.",
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps({"best": best, "eligible_count": len(eligible)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
