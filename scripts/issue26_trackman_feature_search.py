"""V16: 신뢰도 높은 익명 ID 매칭으로 Trackman 물리 피처를 시간 검증한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SRC = Path.home() / "Downloads" / "LG_Aimers" / "work" / "src"
TRACKMAN_PATH = Path.home() / "Downloads" / "LG_Aimers" / "open" / "data" / "trackman_history.csv"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from common_fe import CATS, ID, TGT, add_fe  # noqa: E402
from exp33_multitask_nn import P_CB, calibrate, prep_v11, run_cat, score  # noqa: E402
try:  # 스크립트 직접 실행과 pytest 패키지 import를 모두 지원한다.
    from issue26_trackman_player_mapping import build_mapping  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - import 경로만 다르다.
    from scripts.issue26_trackman_player_mapping import build_mapping  # noqa: E402


RESULT_PATH = PROJECT_ROOT / "outputs" / "issue26_trackman_feature_search.json"
METRICS = [
    "rel_speed",
    "spin_rate",
    "induced_vert_break",
    "horz_break",
    "extension",
    "rel_height",
    "rel_side",
    "zone_speed",
]
PITCH_GROUPS = ["fastball", "breaking", "offspeed"]


def build_temporal_features(mapping, trackman, seasons, threshold):
    mapping = mapping[mapping["score"] > threshold].copy()
    annual = trackman.groupby(["pitcher_trackman_id", "season"])[METRICS].agg(["mean", "std"])
    counts = trackman.groupby(["pitcher_trackman_id", "season"]).size().rename("n")
    mix = (
        trackman.groupby(["pitcher_trackman_id", "season", "pitch_type_group"]).size()
        .unstack(fill_value=0).reindex(columns=PITCH_GROUPS, fill_value=0)
    )
    mix = mix.div(mix.sum(axis=1).replace(0, 1), axis=0)
    rows = []
    for match in mapping.itertuples(index=False):
        trackman_id = match.pitcher_trackman_id
        try:
            player = annual.loc[trackman_id]
            player_counts = counts.loc[trackman_id]
            player_mix = mix.loc[trackman_id]
        except KeyError:
            continue
        for target_season in seasons:
            prior = player[player.index < target_season]
            if prior.empty:
                continue
            prior_counts = player_counts.reindex(prior.index).fillna(0).to_numpy(float)
            last_season = int(prior.index.max())
            last = prior.loc[last_season]
            row = {
                "pitcher_id": int(match.pitcher_id),
                "season": int(target_season),
                "tm_available": 1.0,
                "tm_mapping_score": float(match.score),
                "tm_mapping_margin": float(match.margin),
                "tm_last_n_log": float(np.log1p(player_counts.loc[last_season])),
                "tm_history_n_log": float(np.log1p(prior_counts.sum())),
                "tm_year_gap": int(target_season - last_season),
            }
            for metric in METRICS:
                means = prior[(metric, "mean")].to_numpy(float)
                valid = np.isfinite(means) & (prior_counts > 0)
                career = (
                    float(np.average(means[valid], weights=prior_counts[valid]))
                    if valid.any() else np.nan
                )
                last_mean = float(last[(metric, "mean")])
                row[f"tm_{metric}_last"] = last_mean
                row[f"tm_{metric}_std_last"] = float(last[(metric, "std")])
                row[f"tm_{metric}_career"] = career
                row[f"tm_{metric}_trend"] = last_mean - career
            prior_mix = player_mix[player_mix.index < target_season]
            last_mix = player_mix.loc[last_season]
            mix_weights = player_counts.reindex(prior_mix.index).fillna(0).to_numpy(float)
            for group in PITCH_GROUPS:
                values = prior_mix[group].to_numpy(float)
                career = float(np.average(values, weights=mix_weights)) if mix_weights.sum() else np.nan
                row[f"tm_mix_{group}_last"] = float(last_mix[group])
                row[f"tm_mix_{group}_career"] = career
                row[f"tm_mix_{group}_trend"] = float(last_mix[group] - career)
            rows.append(row)
    return pd.DataFrame(rows)


def attach(frame, features):
    original_index = frame.index
    output = frame.merge(features, on=["pitcher_id", "season"], how="left", sort=False)
    output.index = original_index
    tm_columns = [column for column in features if column not in ("pitcher_id", "season")]
    output["tm_available"] = output["tm_available"].fillna(0.0)
    return output, tm_columns


def run_candidate(train, valid, features):
    model = CatBoostClassifier(
        random_seed=1,
        cat_features=[features.index(column) for column in CATS],
        **P_CB,
    )
    model.fit(train[features], train[TGT])
    return model.predict_proba(train[features])[:, 1], model.predict_proba(valid[features])[:, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=["2024_full"])
    parser.add_argument("--thresholds", nargs="*", type=float, default=[0.9, 1.1])
    args = parser.parse_args()
    started = time.time()
    raw = pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig")
    frame = add_fe(raw)
    trackman = pd.read_csv(TRACKMAN_PATH, encoding="utf-8-sig")
    season, month = frame["season"], frame["game_month"]
    folds = [
        ("2024_full", season < 2024, season == 2024, 2024, "full"),
        ("2023_full", season < 2023, season == 2023, 2023, "R"),
        (
            "2024_07_10", (season < 2024) | ((season == 2024) & (month <= 6)),
            (season == 2024) & (month >= 7), 2024, "full",
        ),
        (
            "2023_07_10", (season < 2023) | ((season == 2023) & (month <= 6)),
            (season == 2023) & (month >= 7), 2023, "R",
        ),
    ]
    folds = [fold for fold in folds if fold[0] in args.folds]
    results = {}
    for fold_name, train_mask, valid_mask, target_year, mode in folds:
        print(f"\n== {fold_name}", flush=True)
        train, valid = prep_v11(frame, train_mask, valid_mask, target_year)
        base_features = [column for column in train if column not in (ID, TGT)]
        cache_path = PROJECT_ROOT / "outputs" / f"issue26_cat_{fold_name}.npz"
        if cache_path.exists():
            cached = np.load(cache_path)
            base_train, base_valid = cached["train"], cached["valid"]
        else:
            base_train, base_valid = run_cat(train, valid, base_features)
            np.savez_compressed(cache_path, train=base_train, valid=base_valid)
        y = valid[TGT].to_numpy()
        mask = valid["game_type"].to_numpy() == 0 if mode == "R" else np.ones(len(valid), bool)
        base_probability = calibrate(train, base_train, base_valid, target_year)
        base_score = score(y[mask], base_probability[mask])
        row = {"base_score": base_score, "thresholds": {}}
        mapping = build_mapping(raw[train_mask], trackman[trackman["season"] < target_year])
        for threshold in args.thresholds:
            temporal = build_temporal_features(
                mapping, trackman[trackman["season"] < target_year],
                range(int(frame["season"].min()), target_year + 1), threshold,
            )
            augmented_train, tm_columns = attach(train, temporal)
            augmented_valid, _ = attach(valid, temporal)
            features = base_features + tm_columns
            candidate_train, candidate_valid = run_candidate(
                augmented_train, augmented_valid, features
            )
            probability = calibrate(
                augmented_train, candidate_train, candidate_valid, target_year
            )
            candidate_score = score(y[mask], probability[mask])
            coverage = float(augmented_valid["tm_available"].mean())
            row["thresholds"][str(threshold)] = {
                "score": candidate_score,
                "gain": candidate_score - base_score,
                "coverage": coverage,
                "mapped": int((mapping["score"] > threshold).sum()),
                "feature_count": len(features),
            }
            print(
                f"  threshold={threshold:.1f} gain={candidate_score-base_score:+.2f} "
                f"coverage={coverage:.1%} mapped={(mapping['score'] > threshold).sum()}",
                flush=True,
            )
        results[fold_name] = row
    payload = {"results": results, "elapsed_seconds": time.time() - started}
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
