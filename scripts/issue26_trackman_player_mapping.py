"""팀·시즌 제약을 사용해 익명 pitcher_id와 Trackman ID를 안정적으로 연결한다."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKMAN_PATH = Path.home() / "Downloads" / "LG_Aimers" / "open" / "data" / "trackman_history.csv"
MAPPING_PATH = PROJECT_ROOT / "outputs" / "issue26_pitcher_trackman_mapping.csv"
REPORT_PATH = PROJECT_ROOT / "outputs" / "issue26_trackman_mapping_report.json"

# 팀 프로파일의 전역 Hungarian 결과. MIN_*은 1·2군/연합 표기다.
TEAM_MAP = {
    12: "DOO_BEA",
    13: "MIN_LGT",
    14: "KIW_HER",
    15: "LOT_GIA",
    16: "KIA_TIG",
    17: "HAN_EAG",
    18: "SAM_LIO",
    19: "NC_DIN",
    20: "KT_WIZ",
    21: "LG_TWI",
    22: "MIN_SKW",
    23: "KBO_ARM",
    25: "MIN_HAW",
}


def normalized_profile(frame, id_column, dimensions, index, columns):
    table = (
        frame.groupby([id_column] + dimensions).size().unstack(dimensions, fill_value=0)
        .reindex(index=index, columns=columns, fill_value=0)
    )
    values = table.to_numpy(np.float64)
    values /= np.maximum(values.sum(axis=1, keepdims=True), 1.0)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values


def mode_by_group(frame, group, column):
    return frame.groupby(group)[column].agg(lambda values: values.mode().iloc[0])


def build_mapping(train, trackman):
    train = train.copy()
    train["mapped_team"] = train["pitcher_team_id"].map(TEAM_MAP)
    train["mapped_hand"] = train["pitcher_hand"].map({1: "Left", 2: "Right"})
    dimensions = ["season", "game_month", "game_dayofweek"]
    pitcher_ids = pd.Index(sorted(train["pitcher_id"].unique()))
    trackman_ids = pd.Index(sorted(trackman["pitcher_trackman_id"].unique()))
    columns = pd.MultiIndex.from_product(
        [
            sorted(set(train["season"]) | set(trackman["season"])),
            sorted(set(train["game_month"]) | set(trackman["game_month"])),
            sorted(set(train["game_dayofweek"]) | set(trackman["game_dayofweek"])),
        ]
    )
    left = normalized_profile(train, "pitcher_id", dimensions, pitcher_ids, columns)
    right = normalized_profile(trackman, "pitcher_trackman_id", dimensions, trackman_ids, columns)
    similarity = left @ right.T

    hand_left = mode_by_group(train, "pitcher_id", "mapped_hand").reindex(pitcher_ids)
    hand_right = mode_by_group(trackman, "pitcher_trackman_id", "pitcher_hand").reindex(trackman_ids)
    invalid_hand = hand_left.to_numpy()[:, None] != hand_right.to_numpy()[None, :]
    similarity[invalid_hand] = -9.0

    train_team = (
        train.groupby(["pitcher_id", "season"])["mapped_team"]
        .agg(lambda values: values.mode().iloc[0])
    )
    trackman_team = (
        trackman.groupby(["pitcher_trackman_id", "season"])["pitcher_team"]
        .agg(lambda values: values.mode().iloc[0])
    )
    left_sets = {}
    for (pitcher, season), team in train_team.items():
        left_sets.setdefault(pitcher, set()).add((int(season), str(team)))
    right_sets = {}
    for (pitcher, season), team in trackman_team.items():
        right_sets.setdefault(pitcher, set()).add((int(season), str(team)))

    compatibility = np.zeros_like(similarity)
    for row, pitcher in enumerate(pitcher_ids):
        expected = left_sets.get(pitcher, set())
        seasons = {season for season, _ in expected}
        for column, trackman_id in enumerate(trackman_ids):
            if similarity[row, column] < -1:
                continue
            observed = right_sets.get(trackman_id, set())
            overlapping = [pair in observed for pair in expected if pair[0] in seasons]
            value = float(np.mean(overlapping)) if overlapping else 0.0
            compatibility[row, column] = value
            if value == 0.0:
                similarity[row, column] = -9.0
            else:
                similarity[row, column] += 0.35 * value

    row_indices, column_indices = linear_sum_assignment(-similarity)
    second_best = np.partition(similarity, -2, axis=1)[:, -2]
    rows = []
    for row, column in zip(row_indices, column_indices):
        rows.append(
            {
                "pitcher_id": int(pitcher_ids[row]),
                "pitcher_trackman_id": int(trackman_ids[column]),
                "score": float(similarity[row, column]),
                "profile_similarity": float(left[row] @ right[column]),
                "team_compatibility": float(compatibility[row, column]),
                "margin": float(similarity[row, column] - second_best[row]),
            }
        )
    return pd.DataFrame(rows)


def validate_pitch_mix(train, trackman, mapping):
    latest = train.loc[train.groupby("pitcher_id")["asof_pitcher_n"].idxmax()]
    train_mix = latest.set_index("pitcher_id")[[
        "asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate"
    ]]
    trackman_mix = (
        trackman.groupby(["pitcher_trackman_id", "pitch_type_group"]).size()
        .unstack(fill_value=0)
    )
    trackman_mix = trackman_mix.div(trackman_mix.sum(axis=1), axis=0)
    joined = mapping.join(train_mix, on="pitcher_id").join(
        trackman_mix[["fastball", "breaking"]], on="pitcher_trackman_id"
    ).dropna()
    report = {}
    for threshold in (0.0, 0.9, 1.1, 1.2):
        subset = joined[joined["score"] > threshold]
        report[str(threshold)] = {
            "n": int(len(subset)),
            "fastball_correlation": float(
                subset["asof_pitcher_fastball_rate"].corr(subset["fastball"])
            ),
            "fastball_mae": float(
                (subset["asof_pitcher_fastball_rate"] - subset["fastball"]).abs().mean()
            ),
            "breaking_correlation": float(
                subset["asof_pitcher_breaking_rate"].corr(subset["breaking"])
            ),
            "breaking_mae": float(
                (subset["asof_pitcher_breaking_rate"] - subset["breaking"]).abs().mean()
            ),
        }
    return report


def main():
    started = time.time()
    train = pd.read_csv(
        PROJECT_ROOT / "data" / "train.csv",
        encoding="utf-8-sig",
        usecols=[
            "season", "game_month", "game_dayofweek", "pitcher_id", "pitcher_hand",
            "pitcher_team_id", "asof_pitcher_n", "asof_pitcher_fastball_rate",
            "asof_pitcher_breaking_rate",
        ],
    )
    trackman = pd.read_csv(
        TRACKMAN_PATH,
        encoding="utf-8-sig",
        usecols=[
            "season", "game_month", "game_dayofweek", "pitcher_trackman_id",
            "pitcher_hand", "pitcher_team", "pitch_type_group",
        ],
    )
    mapping = build_mapping(train, trackman)
    report = validate_pitch_mix(train, trackman, mapping)
    MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(MAPPING_PATH, index=False)
    payload = {
        "mapped": int(len(mapping)),
        "high_confidence_1_1": int((mapping["score"] > 1.1).sum()),
        "validation": report,
        "elapsed_seconds": time.time() - started,
    }
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
