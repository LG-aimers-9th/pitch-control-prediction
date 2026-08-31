"""V14 tree+deep ensemble에 V11 시간 OOF 잔차 expert를 전이 검증한다."""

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

from common_fe import ID, TGT, add_fe  # noqa: E402
from exp33_multitask_nn import calibrate, prep_v11, score  # noqa: E402


CAT_CACHE = PROJECT_ROOT / "outputs" / "issue26_cat_2024_full.npz"
RESIDUAL_PREDICTIONS = PROJECT_ROOT / "outputs" / "issue21_residual_predictions.csv"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue28_v18_residual_transfer.json"
ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50)
MONTH_CUTOFFS = (7, 8, 10)


def apply_transfer(probability, correction, game_type, month, alpha, cutoff):
    result = np.asarray(probability, dtype=float).copy()
    gate = (np.asarray(game_type) == 0) & (np.asarray(month) <= int(cutoff))
    result[gate] += float(alpha) * np.asarray(correction, dtype=float)[gate]
    return np.clip(result, 0.001, 0.999)


def main():
    frame = add_fe(pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig"))
    train, valid = prep_v11(frame, frame.season < 2024, frame.season == 2024, 2024)
    cached = np.load(CAT_CACHE)
    baseline = calibrate(train, cached["train"], cached["valid"], 2024)
    residual = pd.read_csv(
        RESIDUAL_PREDICTIONS, usecols=[ID, "residual_correction"]
    )
    audit = valid[[ID, TGT, "game_type", "game_month"]].merge(
        residual, on=ID, how="left", validate="one_to_one"
    )
    correction = audit.residual_correction.fillna(0.0).to_numpy(float)
    regular = audit.game_type.to_numpy() == 0
    target = audit[TGT].to_numpy(float)
    baseline_score = score(target[regular], baseline[regular])
    rows = []
    for cutoff in MONTH_CUTOFFS:
        for alpha in ALPHAS:
            probability = apply_transfer(
                baseline, correction, audit.game_type, audit.game_month, alpha, cutoff
            )
            candidate_score = score(target[regular], probability[regular])
            rows.append({
                "alpha": alpha,
                "month_cutoff": cutoff,
                "baseline_score": baseline_score,
                "candidate_score": candidate_score,
                "gain": candidate_score - baseline_score,
            })
    table = pd.DataFrame(rows).sort_values("gain", ascending=False).reset_index(drop=True)
    recommended = table[(table.alpha == 0.25) & (table.month_cutoff == 8)].iloc[0].to_dict()
    aggressive = table.iloc[0].to_dict()
    payload = {
        "validation": "2023-train to 2024-full OOF; residual trained without 2024 labels",
        "baseline": "V14 CatBoost component with production-identical blind calibration",
        "recommended": recommended,
        "aggressive": aggressive,
        "trials": table.to_dict(orient="records"),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps({"recommended": recommended, "aggressive": aggressive}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
