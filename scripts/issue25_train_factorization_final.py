"""전체 학습 데이터로 V15 R리그 전용 Factorization Machine을 학습한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SRC = Path.home() / "Downloads" / "LG_Aimers" / "work" / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from common_fe import (  # noqa: E402
    CATS,
    TGT,
    add_career_profile,
    add_fe,
    add_inseason_all,
    add_interact_train,
    build_cum_tables,
    build_interact_by_season,
    build_prior_tables,
    find_offset,
    inseason_global_priors,
    robust_target,
)
from issue25_factorization_challenger import (  # noqa: E402
    EPOCHS,
    NUMERIC_COLUMNS,
    RANK,
    FactorizationMachine,
)


MODEL_PATH = PROJECT_ROOT / "outputs" / "issue25_fm.npz"
META_PATH = PROJECT_ROOT / "outputs" / "issue25_fm_meta.json"


def prepare_training_frame():
    frame = add_fe(pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig"))
    global_priors = inseason_global_priors(frame)
    frame = add_inseason_all(
        frame, build_prior_tables(frame, by_season=True), global_priors, by_season=True
    )
    target_season = int(frame["season"].max()) + 1
    frame = add_career_profile(
        frame, build_cum_tables(frame, target_season=target_season), global_priors
    )
    frame = add_interact_train(frame, build_interact_by_season(frame, ["bh"]), ["bh"])
    return frame, target_season


def build_full_design(frame):
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    cat_matrix = encoder.fit_transform(frame[CATS].astype(str))
    numeric = frame[NUMERIC_COLUMNS].to_numpy(np.float32)
    mean = np.nanmean(numeric, axis=0)
    scale = np.nanstd(numeric, axis=0)
    mean[~np.isfinite(mean)] = 0.0
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    numeric = np.nan_to_num((numeric - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    numeric = np.clip(numeric, -5.0, 5.0)
    design = sparse.hstack([cat_matrix, sparse.csr_matrix(numeric)], format="csr")
    return design, encoder, mean.astype(np.float32), scale.astype(np.float32)


def main():
    started = time.time()
    frame, target_season = prepare_training_frame()
    design, encoder, mean, scale = build_full_design(frame)
    model = FactorizationMachine(rank=RANK, seed=42).fit(
        design, frame[TGT].to_numpy(), epochs=EPOCHS
    )

    raw = model.predict_proba(design)
    latest = frame["season"].to_numpy() == int(frame["season"].max())
    target, target_mode = robust_target(frame, target_season, list(range(3, 11)))
    anchor = float(raw[latest].mean())
    cap = min(anchor, max(target, anchor - 0.08))
    offset = find_offset(raw[latest], cap) if cap < anchor - 1e-9 else 0.0

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        MODEL_PATH,
        bias=np.array(model.bias, dtype=np.float64),
        linear=model.linear.astype(np.float32),
        factor=model.factor.astype(np.float32),
        num_mean=mean,
        num_scale=scale,
        fm_offset=np.array(offset, dtype=np.float64),
    )
    metadata = {
        "version": "issue25_v15_factorization_machine",
        "rank": RANK,
        "epochs": EPOCHS,
        "cats": list(CATS),
        "categories": [[str(value) for value in values] for values in encoder.categories_],
        "numeric_columns": NUMERIC_COLUMNS,
        "n_features": int(design.shape[1]),
        "n_rows": int(design.shape[0]),
        "target_season": target_season,
        "target": float(target),
        "target_mode": target_mode,
        "anchor_season": int(frame["season"].max()),
        "anchor_mean": anchor,
        "cap_target": float(cap),
        "offset": float(offset),
        "elapsed_seconds": time.time() - started,
    }
    META_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
