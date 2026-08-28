"""991점 V11 기준의 OOF 오차만 학습하는 보수적 잔차 CatBoost 실험."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.issue17_v9_reproduction import CONTEXT_FEATURE_COLUMNS  # noqa: E402
from src.utils import ID_COL, TARGET_COL, brier_score, find_data_dir, load_competition_data  # noqa: E402
from src.v9_features import V9_CATEGORICAL_COLUMNS, add_v9_context_features  # noqa: E402


OOF_PATH = PROJECT_ROOT / "outputs" / "issue21_v11_baseline_oof.csv"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue21_residual_result.json"
PREDICTION_PATH = PROJECT_ROOT / "outputs" / "issue21_residual_predictions.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "issue21_residual_final.cbm"

CONFIGS = (
    {"name": "d4_i180", "depth": 4, "iterations": 180, "learning_rate": 0.03, "l2_leaf_reg": 60.0},
    {"name": "d5_i220", "depth": 5, "iterations": 220, "learning_rate": 0.025, "l2_leaf_reg": 70.0},
    {"name": "d6_i260", "depth": 6, "iterations": 260, "learning_rate": 0.02, "l2_leaf_reg": 90.0},
)
ALPHAS = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
MONTH_CUTOFFS = (7, 8)


def make_model(config):
    return CatBoostRegressor(
        iterations=config["iterations"],
        learning_rate=config["learning_rate"],
        depth=config["depth"],
        l2_leaf_reg=config["l2_leaf_reg"],
        loss_function="RMSE",
        bootstrap_type="Bernoulli",
        subsample=0.8,
        random_strength=1.0,
        random_seed=42,
        allow_writing_files=False,
        thread_count=6,
        verbose=False,
    )


def add_baseline_features(frame):
    result = add_v9_context_features(frame)
    probability = result["baseline_probability"].clip(1e-6, 1 - 1e-6)
    result["baseline_logit"] = np.log(probability / (1.0 - probability))
    result["baseline_uncertainty"] = probability * (1.0 - probability)
    return result


def candidate_score(y, baseline, correction, months, alpha, month_cutoff):
    gate = (np.asarray(months) <= int(month_cutoff)).astype(float)
    probability = np.clip(
        baseline + float(alpha) * correction * gate,
        0.001,
        0.999,
    )
    return brier_score(y, probability), probability


def main():
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    oof = pd.read_csv(OOF_PATH)
    source_columns = [column for column in test.columns if column != ID_COL]
    frame = train[[ID_COL, TARGET_COL, *source_columns]].merge(
        oof[[ID_COL, "fold", "baseline_probability"]],
        on=ID_COL,
        validate="one_to_one",
    )
    frame = add_baseline_features(frame)
    feature_columns = [
        *source_columns,
        *CONTEXT_FEATURE_COLUMNS,
        "baseline_probability",
        "baseline_logit",
        "baseline_uncertainty",
    ]
    categorical = [column for column in V9_CATEGORICAL_COLUMNS if column in feature_columns]

    regular = frame[frame["game_type"] == 0].copy()
    train_2023 = regular[regular["fold"] == "2023_full"].copy()
    valid_2024 = regular[regular["fold"] == "2024_full"].copy()
    inner_train = train_2023[train_2023["game_month"] <= 6].copy()
    inner_valid = train_2023[train_2023["game_month"] >= 7].copy()
    rows = []
    outer_predictions = {}

    for config in CONFIGS:
        inner_target = (
            inner_train[TARGET_COL] - inner_train["baseline_probability"]
        )
        inner_target = inner_target - float(inner_target.mean())
        inner_model = make_model(config)
        inner_model.fit(
            inner_train[feature_columns], inner_target, cat_features=categorical
        )
        inner_correction = inner_model.predict(inner_valid[feature_columns])

        outer_target = train_2023[TARGET_COL] - train_2023["baseline_probability"]
        outer_target = outer_target - float(outer_target.mean())
        outer_model = make_model(config)
        outer_model.fit(
            train_2023[feature_columns], outer_target, cat_features=categorical
        )
        outer_correction = outer_model.predict(valid_2024[feature_columns])
        outer_predictions[config["name"]] = outer_correction

        for month_cutoff in MONTH_CUTOFFS:
            for alpha in ALPHAS:
                inner_brier, _ = candidate_score(
                    inner_valid[TARGET_COL],
                    inner_valid["baseline_probability"],
                    inner_correction,
                    inner_valid["game_month"],
                    alpha,
                    month_cutoff,
                )
                outer_brier, outer_probability = candidate_score(
                    valid_2024[TARGET_COL],
                    valid_2024["baseline_probability"],
                    outer_correction,
                    valid_2024["game_month"],
                    alpha,
                    month_cutoff,
                )
                late_mask = valid_2024["game_month"].to_numpy() >= 9
                inner_baseline = brier_score(
                    inner_valid[TARGET_COL], inner_valid["baseline_probability"]
                )
                outer_baseline = brier_score(
                    valid_2024[TARGET_COL], valid_2024["baseline_probability"]
                )
                late_baseline = brier_score(
                    valid_2024.loc[late_mask, TARGET_COL],
                    valid_2024.loc[late_mask, "baseline_probability"],
                )
                late_brier = brier_score(
                    valid_2024.loc[late_mask, TARGET_COL], outer_probability[late_mask]
                )
                deltas = np.array(
                    [
                        (inner_brier - inner_baseline) * 100000.0,
                        (outer_brier - outer_baseline) * 100000.0,
                        (late_brier - late_baseline) * 100000.0,
                    ]
                )
                rows.append(
                    {
                        **config,
                        "alpha": alpha,
                        "month_cutoff": month_cutoff,
                        "inner_2023_jul_oct_delta_x100k": deltas[0],
                        "outer_2024_r_delta_x100k": deltas[1],
                        "outer_2024_late_r_delta_x100k": deltas[2],
                        "objective": float(deltas.mean() + 0.5 * max(0.0, deltas.max())),
                    }
                )
        del inner_model, outer_model
        gc.collect()

    table = pd.DataFrame(rows).sort_values("objective").reset_index(drop=True)
    eligible = table[
        (table["inner_2023_jul_oct_delta_x100k"] < 0)
        & (table["outer_2024_r_delta_x100k"] < 0)
        & (table["outer_2024_late_r_delta_x100k"] <= 0)
    ]
    best = (eligible.iloc[0] if not eligible.empty else table.iloc[0]).to_dict()
    best_correction = outer_predictions[best["name"]]
    _, corrected = candidate_score(
        valid_2024[TARGET_COL],
        valid_2024["baseline_probability"],
        best_correction,
        valid_2024["game_month"],
        best["alpha"],
        best["month_cutoff"],
    )
    prediction_output = valid_2024[[ID_COL, TARGET_COL, "game_month"]].copy()
    prediction_output["baseline_probability"] = valid_2024["baseline_probability"].to_numpy()
    prediction_output["residual_correction"] = best_correction
    prediction_output["corrected_probability"] = corrected
    prediction_output.to_csv(PREDICTION_PATH, index=False, encoding="utf-8-sig")

    final_target = regular[TARGET_COL] - regular["baseline_probability"]
    final_target = final_target - float(final_target.mean())
    final_config = next(config for config in CONFIGS if config["name"] == best["name"])
    final_model = make_model(final_config)
    final_model.fit(regular[feature_columns], final_target, cat_features=categorical)
    final_model.save_model(MODEL_PATH)
    payload = {
        "baseline": "V9 seed6 90% + V9 450-tree seed2 10% (public LB 991)",
        "training_rows": len(train_2023),
        "validation_rows": len(valid_2024),
        "feature_columns": feature_columns,
        "categorical_columns": categorical,
        "best": best,
        "eligible_count": len(eligible),
        "trials": table.to_dict(orient="records"),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print(json.dumps({"best": best, "eligible_count": len(eligible)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
