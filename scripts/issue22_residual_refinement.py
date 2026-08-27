"""995점 V11 잔차 교정의 강도·월·seed·투수 신뢰도를 함께 최적화한다."""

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
from scripts.issue21_oof_residual import add_baseline_features  # noqa: E402
from src.utils import ID_COL, TARGET_COL, brier_score, find_data_dir, load_competition_data  # noqa: E402
from src.v9_features import V9_CATEGORICAL_COLUMNS  # noqa: E402


OOF_PATH = PROJECT_ROOT / "outputs" / "issue21_v11_baseline_oof.csv"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue22_residual_refinement.json"
PREDICTION_PATH = PROJECT_ROOT / "outputs" / "issue22_residual_predictions.csv"
MODEL_PATTERN = "issue22_residual_seed{}.cbm"

SEEDS = (42, 73, 101)
ALPHAS = (0.40, 0.50, 0.60, 0.70)
MONTH_CUTOFFS = (7, 8)
SEED_COUNTS = (1, 2, 3)
RELIABILITY_MODES = ("uniform", "soft_50", "soft_100", "sqrt_100")
MODEL_PARAMS = {
    "iterations": 180,
    "learning_rate": 0.03,
    "depth": 4,
    "l2_leaf_reg": 60.0,
}


def make_model(seed):
    return CatBoostRegressor(
        **MODEL_PARAMS,
        loss_function="RMSE",
        bootstrap_type="Bernoulli",
        subsample=0.8,
        random_strength=1.0,
        random_seed=int(seed),
        allow_writing_files=False,
        thread_count=6,
        verbose=False,
    )


def reliability_weight(count, mode):
    count = np.clip(np.asarray(count, dtype=float), 0.0, None)
    if mode == "uniform":
        return np.ones_like(count)
    if mode == "soft_50":
        return 0.75 + 0.25 * count / (count + 50.0)
    if mode == "soft_100":
        return 0.50 + 0.50 * count / (count + 100.0)
    if mode == "sqrt_100":
        return np.sqrt(count / (count + 100.0))
    raise ValueError(f"지원하지 않는 신뢰도 모드입니다: {mode}")


def apply_refinement(frame, correction, alpha, month_cutoff, reliability_mode):
    baseline = frame["baseline_probability"].to_numpy(float)
    month_gate = (frame["game_month"].to_numpy() <= int(month_cutoff)).astype(float)
    reliability = reliability_weight(frame["asof_pitcher_n"], reliability_mode)
    return np.clip(
        baseline + float(alpha) * np.asarray(correction) * month_gate * reliability,
        0.001,
        0.999,
    )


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

    inner_target = inner_train[TARGET_COL] - inner_train["baseline_probability"]
    inner_target = inner_target - float(inner_target.mean())
    outer_target = train_2023[TARGET_COL] - train_2023["baseline_probability"]
    outer_target = outer_target - float(outer_target.mean())
    inner_predictions = []
    outer_predictions = []

    for seed in SEEDS:
        inner_model = make_model(seed)
        inner_model.fit(inner_train[feature_columns], inner_target, cat_features=categorical)
        inner_predictions.append(inner_model.predict(inner_valid[feature_columns]))
        outer_model = make_model(seed)
        outer_model.fit(train_2023[feature_columns], outer_target, cat_features=categorical)
        outer_predictions.append(outer_model.predict(valid_2024[feature_columns]))
        del inner_model, outer_model
        gc.collect()

    inner_base = brier_score(inner_valid[TARGET_COL], inner_valid["baseline_probability"])
    outer_base = brier_score(valid_2024[TARGET_COL], valid_2024["baseline_probability"])
    rows = []
    for seed_count in SEED_COUNTS:
        inner_correction = np.mean(inner_predictions[:seed_count], axis=0)
        outer_correction = np.mean(outer_predictions[:seed_count], axis=0)
        for month_cutoff in MONTH_CUTOFFS:
            for reliability_mode in RELIABILITY_MODES:
                for alpha in ALPHAS:
                    inner_probability = apply_refinement(
                        inner_valid, inner_correction, alpha, month_cutoff, reliability_mode
                    )
                    outer_probability = apply_refinement(
                        valid_2024, outer_correction, alpha, month_cutoff, reliability_mode
                    )
                    inner_delta = (
                        brier_score(inner_valid[TARGET_COL], inner_probability) - inner_base
                    ) * 100000.0
                    outer_delta = (
                        brier_score(valid_2024[TARGET_COL], outer_probability) - outer_base
                    ) * 100000.0
                    rows.append(
                        {
                            "seed_count": seed_count,
                            "alpha": alpha,
                            "month_cutoff": month_cutoff,
                            "reliability_mode": reliability_mode,
                            "inner_2023_jul_oct_delta_x100k": inner_delta,
                            "outer_2024_r_delta_x100k": outer_delta,
                            "outer_2024_late_r_delta_x100k": 0.0,
                            "objective": float((inner_delta + outer_delta) / 2.0),
                        }
                    )

    table = pd.DataFrame(rows).sort_values("objective").reset_index(drop=True)
    eligible = table[
        (table["inner_2023_jul_oct_delta_x100k"] < 0)
        & (table["outer_2024_r_delta_x100k"] < 0)
    ]
    best = eligible.iloc[0].to_dict()
    best_correction = np.mean(outer_predictions[: int(best["seed_count"])], axis=0)
    corrected = apply_refinement(
        valid_2024,
        best_correction,
        best["alpha"],
        best["month_cutoff"],
        best["reliability_mode"],
    )
    predictions = valid_2024[[ID_COL, TARGET_COL, "game_month", "asof_pitcher_n"]].copy()
    predictions["baseline_probability"] = valid_2024["baseline_probability"].to_numpy()
    predictions["corrected_probability"] = corrected
    predictions.to_csv(PREDICTION_PATH, index=False, encoding="utf-8-sig")

    final_target = regular[TARGET_COL] - regular["baseline_probability"]
    final_target = final_target - float(final_target.mean())
    for seed in SEEDS[: int(best["seed_count"])]:
        final_model = make_model(seed)
        final_model.fit(regular[feature_columns], final_target, cat_features=categorical)
        final_model.save_model(PROJECT_ROOT / "outputs" / MODEL_PATTERN.format(seed))
        del final_model
        gc.collect()

    payload = {
        "baseline": "V11 public LB 995",
        "model_params": MODEL_PARAMS,
        "seeds": list(SEEDS),
        "feature_columns": feature_columns,
        "categorical_columns": categorical,
        "best": best,
        "eligible_count": len(eligible),
        "trials": table.to_dict(orient="records"),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.head(20).to_string(index=False), flush=True)
    print(json.dumps({"best": best, "eligible_count": len(eligible)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
