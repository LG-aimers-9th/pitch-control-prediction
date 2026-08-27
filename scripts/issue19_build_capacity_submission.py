"""6-seed V9 90%와 450-tree V9 10%를 혼합한 도전형 제출을 만든다."""

from __future__ import annotations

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

from scripts.issue17_v9_reproduction import build_final_training_features, make_v9_catboost  # noqa: E402
from src.modeling import estimate_robust_target_rate, find_logit_offset_for_mean, positive_class_probability  # noqa: E402
from src.utils import ID_COL, TARGET_COL, find_data_dir, load_competition_data  # noqa: E402
from src.v9_features import V9_CATEGORICAL_COLUMNS  # noqa: E402


SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue19_v9_seed6.zip"
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue19_v9_capacity_blend.zip"
LONG_SEEDS = (11, 29)
LONG_ITERATIONS = 450


OLD_INFERENCE = '''    paths = sorted(glob.glob(os.path.join(MODEL_DIR, "cb_seed*.cbm")))
    preds = np.zeros(len(X), dtype=np.float64)
    for pth in paths:
        m = CatBoostClassifier()
        m.load_model(pth)
        preds += m.predict_proba(X)[:, 1]
    preds /= max(len(paths), 1)
    print(f"raw pred mean={preds.mean():.5f} (models={len(paths)})")'''

NEW_INFERENCE = '''    model_weights = meta.get("model_weights", {})
    paths = sorted(glob.glob(os.path.join(MODEL_DIR, "cb_*.cbm")))
    preds = np.zeros(len(X), dtype=np.float64)
    total_weight = 0.0
    for pth in paths:
        m = CatBoostClassifier()
        m.load_model(pth)
        weight = float(model_weights.get(os.path.basename(pth), 1.0))
        preds += weight * m.predict_proba(X)[:, 1]
        total_weight += weight
    preds /= max(total_weight, 1e-12)
    print(f"raw pred mean={preds.mean():.5f} (models={len(paths)})")'''


def main():
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    base_columns = [column for column in test.columns if column != ID_COL]
    features, columns, _, _, _, _ = build_final_training_features(train, base_columns)
    latest_mask = features["season"] == features["season"].max()
    latest = features.loc[latest_mask, columns]

    with tempfile.TemporaryDirectory(prefix="issue19_capacity_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        model_dir = package / "model"
        stable_latest = []
        for seed in range(1, 7):
            model = CatBoostClassifier()
            model.load_model(model_dir / f"cb_seed{seed}.cbm")
            stable_latest.append(positive_class_probability(model, latest))
            del model

        long_latest = []
        for seed in LONG_SEEDS:
            model = make_v9_catboost(seed, LONG_ITERATIONS, verbose=100)
            model.fit(
                features[columns],
                features[TARGET_COL],
                cat_features=[c for c in V9_CATEGORICAL_COLUMNS if c in columns],
            )
            filename = f"cb_long_seed{seed}.cbm"
            model.save_model(model_dir / filename)
            long_latest.append(positive_class_probability(model, latest))
            print(f"long seed {seed} 준비 완료", flush=True)
            del model
            gc.collect()

        raw_latest = 0.9 * np.mean(stable_latest, axis=0) + 0.1 * np.mean(long_latest, axis=0)
        target_result = estimate_robust_target_rate(train, target_year=2025)
        anchor = float(raw_latest.mean())
        target = min(anchor, max(float(target_result["target_rate"]), anchor - 0.08))
        offset = find_logit_offset_for_mean(raw_latest, target) if target < anchor else 0.0
        metadata_path = model_dir / "meta.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.update(
            {
                "model_weights": {
                    **{f"cb_seed{seed}.cbm": 0.15 for seed in range(1, 7)},
                    **{f"cb_long_seed{seed}.cbm": 0.05 for seed in LONG_SEEDS},
                },
                "offset": float(offset),
                "anchor_mean": anchor,
                "cap_target": float(target),
                "ensemble_strategy": "v9_seed6_90pct_plus_v9_450tree_seed2_10pct",
            }
        )
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        script_path = package / "script.py"
        script = script_path.read_text(encoding="utf-8")
        if OLD_INFERENCE not in script:
            raise ValueError("V9 추론 코드에서 모델 평균 블록을 찾지 못했습니다.")
        script_path.write_text(script.replace(OLD_INFERENCE, NEW_INFERENCE), encoding="utf-8")

        if OUTPUT_ZIP.exists():
            OUTPUT_ZIP.unlink()
        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package))
    print(f"생성 완료: {OUTPUT_ZIP}", flush=True)


if __name__ == "__main__":
    main()
