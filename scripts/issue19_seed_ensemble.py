"""V9 동일 설정의 seed 수만 늘려 분산 감소 효과를 시간 Fold에서 검증한다."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.issue17_v9_reproduction import (  # noqa: E402
    FULL_ITERATIONS,
    build_temporal_feature_sets,
    make_v9_catboost,
)
from scripts.issue19_optuna_features import make_fold_scoring_mask  # noqa: E402
from src.modeling import (  # noqa: E402
    apply_logit_intercept,
    estimate_robust_target_rate,
    find_logit_offset_for_mean,
    positive_class_probability,
)
from src.utils import ID_COL, TARGET_COL, brier_score, find_data_dir, load_competition_data  # noqa: E402
from src.v9_features import V9_CATEGORICAL_COLUMNS  # noqa: E402


FOLDS = {
    "2023_full": lambda d: (d["season"] < 2023, d["season"] == 2023),
    "2024_full": lambda d: (d["season"] < 2024, d["season"] == 2024),
}
SEEDS = tuple(range(1, 7))
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue19_seed_ensemble.json"
PREDICTION_PATH = PROJECT_ROOT / "outputs" / "issue19_seed_ensemble_predictions.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="V9 1~6 seed 안정성 검증")
    parser.add_argument("--threads", type=int, default=6)
    return parser.parse_args()


def calibrate_blind(raw_valid, raw_latest, train_features, target_year):
    """학습 최신 시즌 예측과 과거 추세만으로 고정 logit offset을 계산한다."""
    target = estimate_robust_target_rate(train_features, target_year=target_year)["target_rate"]
    anchor = float(np.mean(raw_latest))
    capped_target = min(anchor, max(float(target), anchor - 0.08))
    offset = (
        find_logit_offset_for_mean(raw_latest, capped_target)
        if capped_target < anchor - 1e-9
        else 0.0
    )
    return apply_logit_intercept(raw_valid, offset), float(offset)


def main():
    args = parse_args()
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    base_columns = [column for column in test.columns if column != ID_COL]
    rows = []
    prediction_frames = []

    for fold_name, mask_factory in FOLDS.items():
        train_mask, valid_mask = mask_factory(train)
        train_features, valid_features, v9_columns, _, _, _ = build_temporal_feature_sets(
            train.loc[train_mask].copy(),
            train.loc[valid_mask].copy(),
            base_columns,
        )
        latest_mask = train_features["season"] == train_features["season"].max()
        valid_by_seed = []
        latest_by_seed = []
        scoring_mask = make_fold_scoring_mask(fold_name, valid_features)

        for seed in SEEDS:
            started = perf_counter()
            model = make_v9_catboost(seed, FULL_ITERATIONS, verbose=False)
            model.set_params(thread_count=int(args.threads))
            model.fit(
                train_features[v9_columns],
                train_features[TARGET_COL],
                cat_features=[c for c in V9_CATEGORICAL_COLUMNS if c in v9_columns],
                verbose=False,
            )
            valid_by_seed.append(positive_class_probability(model, valid_features[v9_columns]))
            latest_by_seed.append(
                positive_class_probability(model, train_features.loc[latest_mask, v9_columns])
            )
            raw_valid = np.mean(valid_by_seed, axis=0)
            raw_latest = np.mean(latest_by_seed, axis=0)
            probability, offset = calibrate_blind(
                raw_valid,
                raw_latest,
                train_features,
                int(valid_features["season"].max()),
            )
            score = brier_score(
                valid_features.loc[scoring_mask, TARGET_COL],
                probability[scoring_mask],
            )
            rows.append(
                {
                    "fold": fold_name,
                    "seed_count": seed,
                    "brier": score,
                    "delta_vs_seed1_x100k": None,
                    "offset": offset,
                    "elapsed_seconds": perf_counter() - started,
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        ID_COL: valid_features[ID_COL],
                        "fold": fold_name,
                        "seed_count": seed,
                        TARGET_COL: valid_features[TARGET_COL],
                        "probability": probability,
                    }
                )
            )
            print(f"{fold_name} seed 1~{seed}: {score:.9f}", flush=True)
            del model, probability, raw_valid, raw_latest
            gc.collect()

        del train_features, valid_features, valid_by_seed, latest_by_seed
        gc.collect()

    table = pd.DataFrame(rows)
    baselines = table.loc[table["seed_count"] == 1].set_index("fold")["brier"]
    table["delta_vs_seed1_x100k"] = table.apply(
        lambda row: (row["brier"] - baselines[row["fold"]]) * 100000.0,
        axis=1,
    )
    late = pd.concat(prediction_frames, ignore_index=True)
    source = train[[ID_COL, "season", "game_month"]]
    late = late.merge(source, on=ID_COL, how="left", validate="many_to_one")
    late = late[(late["fold"] == "2024_full") & (late["game_month"] >= 9)]
    late_scores = {
        int(seed): brier_score(group[TARGET_COL], group["probability"])
        for seed, group in late.groupby("seed_count")
    }
    late_baseline = late_scores[1]
    summary = {
        "seeds": list(SEEDS),
        "fold_results": table.to_dict(orient="records"),
        "late_2024": {
            str(seed): {
                "brier": score,
                "delta_vs_seed1_x100k": (score - late_baseline) * 100000.0,
            }
            for seed, score in late_scores.items()
        },
    }
    RESULT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        PREDICTION_PATH, index=False, encoding="utf-8-sig"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
