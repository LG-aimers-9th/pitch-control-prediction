"""제공 V9에 동일 설정 seed 3~6을 추가해 6-seed 제출 ZIP을 만든다."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import zipfile

from catboost import CatBoostClassifier
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.issue17_v9_reproduction import (  # noqa: E402
    FULL_ITERATIONS,
    build_final_training_features,
    make_v9_catboost,
)
from src.modeling import (  # noqa: E402
    estimate_robust_target_rate,
    find_logit_offset_for_mean,
    positive_class_probability,
)
from src.utils import ID_COL, TARGET_COL, find_data_dir, load_competition_data  # noqa: E402
from src.v9_features import V9_CATEGORICAL_COLUMNS  # noqa: E402


DEFAULT_SOURCE = Path("/Users/yoohanse/Downloads/LG_Aimers/work/build/submit_v9.zip")
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue19_v9_seed6.zip"
SEEDS = tuple(range(1, 7))


def parse_args():
    parser = argparse.ArgumentParser(description="V9 6-seed 제출 생성")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--threads", type=int, default=6)
    return parser.parse_args()


def main():
    args = parse_args()
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    base_columns = [column for column in test.columns if column != ID_COL]
    features, v9_columns, _, _, _, _ = build_final_training_features(train, base_columns)
    latest_mask = features["season"] == features["season"].max()
    latest = features.loc[latest_mask, v9_columns]

    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="issue19_seed6_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(args.source) as archive:
            archive.extractall(package)
        model_dir = package / "model"
        latest_predictions = []

        for seed in SEEDS:
            path = model_dir / f"cb_seed{seed}.cbm"
            if path.exists():
                model = CatBoostClassifier()
                model.load_model(path)
            else:
                model = make_v9_catboost(seed, FULL_ITERATIONS, verbose=100)
                model.set_params(thread_count=int(args.threads))
                model.fit(
                    features[v9_columns],
                    features[TARGET_COL],
                    cat_features=[c for c in V9_CATEGORICAL_COLUMNS if c in v9_columns],
                )
                model.save_model(path)
            latest_predictions.append(positive_class_probability(model, latest))
            print(f"seed {seed} 준비 완료", flush=True)
            del model
            gc.collect()

        raw_latest = np.mean(latest_predictions, axis=0)
        target_result = estimate_robust_target_rate(train, target_year=2025)
        anchor = float(raw_latest.mean())
        target = min(anchor, max(float(target_result["target_rate"]), anchor - 0.08))
        offset = find_logit_offset_for_mean(raw_latest, target) if target < anchor else 0.0
        meta_path = model_dir / "meta.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata.update(
            {
                "n_seeds": list(SEEDS),
                "target_2025": float(target_result["target_rate"]),
                "target_mode": target_result["mode"],
                "offset": float(offset),
                "cap_target": float(target),
                "anchor_season": int(features["season"].max()),
                "anchor_mean": anchor,
                "ensemble_strategy": "equal_weight_seed_1_to_6",
            }
        )
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        if OUTPUT_ZIP.exists():
            OUTPUT_ZIP.unlink()
        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package))
    print(f"생성 완료: {OUTPUT_ZIP}", flush=True)


if __name__ == "__main__":
    main()
