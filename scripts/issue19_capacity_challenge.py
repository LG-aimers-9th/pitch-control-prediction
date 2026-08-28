"""더 긴 V9 CatBoost를 학습해 안정형 6-seed 모델과의 앙상블을 검증한다."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.issue17_v9_reproduction import build_temporal_feature_sets, make_v9_catboost  # noqa: E402
from scripts.issue19_seed_ensemble import FOLDS, calibrate_blind  # noqa: E402
from src.modeling import positive_class_probability  # noqa: E402
from src.utils import ID_COL, TARGET_COL, brier_score, find_data_dir, load_competition_data  # noqa: E402
from src.v9_features import V9_CATEGORICAL_COLUMNS  # noqa: E402


ITERATIONS = 450
SEEDS = (11, 29)
BLEND_WEIGHTS = (0.10, 0.20, 0.30, 0.50, 1.0)
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue19_capacity_challenge.json"
OOF_PATH = PROJECT_ROOT / "outputs" / "issue21_v11_baseline_oof.csv"


def main():
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    base_columns = [column for column in test.columns if column != ID_COL]
    stable = pd.read_csv(PROJECT_ROOT / "outputs" / "issue19_seed_ensemble_predictions.csv")
    stable = stable[stable["seed_count"] == 6]
    results = []
    oof_frames = []

    for fold_name, mask_factory in FOLDS.items():
        train_mask, valid_mask = mask_factory(train)
        train_features, valid_features, columns, _, _, _ = build_temporal_feature_sets(
            train.loc[train_mask].copy(), train.loc[valid_mask].copy(), base_columns
        )
        latest_mask = train_features["season"] == train_features["season"].max()
        valid_predictions = []
        latest_predictions = []
        for seed in SEEDS:
            model = make_v9_catboost(seed, ITERATIONS, verbose=100)
            model.fit(
                train_features[columns],
                train_features[TARGET_COL],
                cat_features=[c for c in V9_CATEGORICAL_COLUMNS if c in columns],
            )
            valid_predictions.append(positive_class_probability(model, valid_features[columns]))
            latest_predictions.append(
                positive_class_probability(model, train_features.loc[latest_mask, columns])
            )
            del model
            gc.collect()
        challenge, offset = calibrate_blind(
            np.mean(valid_predictions, axis=0),
            np.mean(latest_predictions, axis=0),
            train_features,
            int(valid_features["season"].max()),
        )
        stable_fold = valid_features[[ID_COL, TARGET_COL, "game_type", "game_month"]].merge(
            stable.loc[stable["fold"] == fold_name, [ID_COL, "probability"]],
            on=ID_COL,
            validate="one_to_one",
        )
        if not np.array_equal(stable_fold[ID_COL].to_numpy(), valid_features[ID_COL].to_numpy()):
            raise ValueError("안정형과 도전형 검증 행 순서가 다릅니다.")
        score_mask = (
            stable_fold["game_type"].to_numpy() == 0
            if fold_name == "2023_full"
            else np.ones(len(stable_fold), dtype=bool)
        )
        late_mask = stable_fold["game_month"].to_numpy() >= 9
        y = stable_fold[TARGET_COL].to_numpy()
        stable_probability = stable_fold["probability"].to_numpy()
        stable_brier = brier_score(y[score_mask], stable_probability[score_mask])
        for weight in BLEND_WEIGHTS:
            probability = (1.0 - weight) * stable_probability + weight * challenge
            if weight == 0.10:
                oof_frames.append(
                    pd.DataFrame(
                        {
                            ID_COL: stable_fold[ID_COL],
                            "fold": fold_name,
                            TARGET_COL: y,
                            "baseline_probability": probability,
                        }
                    )
                )
            row = {
                "fold": fold_name,
                "challenge_weight": weight,
                "brier": brier_score(y[score_mask], probability[score_mask]),
                "delta_vs_seed6_x100k": (
                    brier_score(y[score_mask], probability[score_mask]) - stable_brier
                ) * 100000.0,
                "offset": offset,
            }
            if fold_name == "2024_full":
                row["late_brier"] = brier_score(y[late_mask], probability[late_mask])
                row["late_delta_vs_seed6_x100k"] = (
                    row["late_brier"]
                    - brier_score(y[late_mask], stable_probability[late_mask])
                ) * 100000.0
            results.append(row)
        del train_features, valid_features, valid_predictions, latest_predictions
        gc.collect()

    payload = {"iterations": ITERATIONS, "seeds": list(SEEDS), "results": results}
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat(oof_frames, ignore_index=True).to_csv(
        OOF_PATH, index=False, encoding="utf-8-sig"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
