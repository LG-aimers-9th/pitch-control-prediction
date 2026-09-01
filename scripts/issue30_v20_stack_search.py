"""V19의 두 OOF expert 강도와 월 gate를 2024 blind fold에서 공동 탐색한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SRC = Path.home() / "Downloads" / "LG_Aimers" / "work" / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from common_fe import add_fe  # noqa: E402
from exp33_multitask_nn import calibrate, prep_v11, score  # noqa: E402


RESULT_PATH = PROJECT_ROOT / "outputs" / "issue30_v20_stack_search.json"
KEYS = [
    ["pitcher_id", "batter_hand", "game_type"],
    ["pitcher_id", "base_state", "game_type"],
    ["pitcher_team_id", "batter_hand", "game_type"],
    ["pitcher_hand", "batter_hand", "balls_before", "strikes_before", "game_type"],
    ["game_type", "balls_before", "strikes_before", "batter_hand"],
]


def hierarchical_lookup(train, valid, residual, prior_strength=100.0, min_count=100):
    work = train.copy()
    work["residual_for_lookup"] = residual
    global_mean = float(np.mean(residual))
    correction = np.full(len(valid), global_mean, dtype=float)
    covered = np.zeros(len(valid), dtype=bool)
    for columns in KEYS:
        grouped = work.groupby(columns).residual_for_lookup.agg(["sum", "count"])
        matched = grouped.reindex(pd.MultiIndex.from_frame(valid[columns]))
        count = matched["count"].fillna(0).to_numpy(float)
        total = matched["sum"].fillna(0).to_numpy(float)
        candidate = (total + prior_strength * global_mean) / (count + prior_strength)
        use = (count >= min_count) & ~covered
        correction[use] = candidate[use]
        covered |= use
    return correction


def main():
    frame = add_fe(pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig"))
    season = frame.season
    train, valid = prep_v11(frame, season < 2024, season == 2024, 2024)
    cached = np.load(PROJECT_ROOT / "outputs" / "issue26_cat_2024_full.npz")
    baseline_all = calibrate(train, cached["train"], cached["valid"], 2024)
    regular = valid.game_type.to_numpy() == 0
    valid = valid.loc[regular].copy()
    baseline = baseline_all[regular]

    residual_frame = pd.read_csv(
        PROJECT_ROOT / "outputs" / "issue21_residual_predictions.csv",
        usecols=["row_id", "residual_correction"],
    )
    valid = valid.merge(residual_frame, on="row_id", validate="one_to_one")
    catboost_residual = valid.residual_correction.to_numpy(float)

    oof = pd.read_csv(
        PROJECT_ROOT / "outputs" / "issue21_v11_baseline_oof.csv",
        usecols=["row_id", "baseline_probability"],
    )
    history = frame.merge(oof, on="row_id", validate="one_to_one")
    history = history[history.season < 2024].copy()
    history_residual = history.control_success.to_numpy() - history.baseline_probability.to_numpy()
    lookup_residual = hierarchical_lookup(history, valid, history_residual)

    target = valid.control_success.to_numpy(float)
    baseline_score = score(target, baseline)
    trials = []
    for cutoff in (7, 8):
        gate = valid.game_month.to_numpy() <= cutoff
        for residual_alpha in (0.25, 0.35, 0.45, 0.50, 0.60):
            for lookup_alpha in (0.05, 0.10, 0.15, 0.20):
                probability = baseline.copy()
                probability[gate] += (
                    residual_alpha * catboost_residual[gate]
                    + lookup_alpha * lookup_residual[gate]
                )
                probability = np.clip(probability, 0.001, 0.999)
                candidate_score = score(target, probability)
                trials.append({
                    "month_cutoff": cutoff,
                    "residual_alpha": residual_alpha,
                    "lookup_alpha": lookup_alpha,
                    "baseline_score": baseline_score,
                    "candidate_score": candidate_score,
                    "gain": candidate_score - baseline_score,
                })
    table = pd.DataFrame(trials).sort_values("gain", ascending=False).reset_index(drop=True)
    best = table.iloc[0].to_dict()
    recommended = table[
        (table.month_cutoff == 7)
        & (table.residual_alpha == 0.45)
        & (table.lookup_alpha == 0.15)
    ].iloc[0].to_dict()
    payload = {
        "actual_v19_score": 1026.0,
        "validation": "2023-trained experts to 2024 blind fold",
        "best": best,
        "recommended": recommended,
        "trials": table.to_dict(orient="records"),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.head(20).to_string(index=False))
    print(json.dumps({"best": best, "recommended": recommended}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
