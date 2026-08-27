"""학습된 안정형·450-tree 모델의 혼합 가중치별 제출 ZIP을 생성한다."""

from __future__ import annotations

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

from scripts.issue17_v9_reproduction import build_final_training_features  # noqa: E402
from src.modeling import estimate_robust_target_rate, find_logit_offset_for_mean, positive_class_probability  # noqa: E402
from src.utils import ID_COL, find_data_dir, load_competition_data  # noqa: E402


SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue19_v9_capacity_blend.zip"
WEIGHTS = (0.20, 0.30)


def main():
    train, test, _ = load_competition_data(find_data_dir(PROJECT_ROOT))
    base_columns = [column for column in test.columns if column != ID_COL]
    features, columns, _, _, _, _ = build_final_training_features(train, base_columns)
    latest = features.loc[features["season"] == features["season"].max(), columns]
    target_result = estimate_robust_target_rate(train, target_year=2025)

    with tempfile.TemporaryDirectory(prefix="issue19_weights_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        model_dir = package / "model"
        stable_predictions = []
        long_predictions = []
        for path in sorted(model_dir.glob("cb_*.cbm")):
            model = CatBoostClassifier()
            model.load_model(path)
            probability = positive_class_probability(model, latest)
            if path.name.startswith("cb_long_"):
                long_predictions.append(probability)
            else:
                stable_predictions.append(probability)
        stable_mean = np.mean(stable_predictions, axis=0)
        long_mean = np.mean(long_predictions, axis=0)
        metadata_path = model_dir / "meta.json"

        for long_weight in WEIGHTS:
            stable_weight = 1.0 - long_weight
            raw_latest = stable_weight * stable_mean + long_weight * long_mean
            anchor = float(raw_latest.mean())
            target = min(
                anchor,
                max(float(target_result["target_rate"]), anchor - 0.08),
            )
            offset = find_logit_offset_for_mean(raw_latest, target) if target < anchor else 0.0
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata.update(
                {
                    "model_weights": {
                        **{f"cb_seed{seed}.cbm": stable_weight / 6.0 for seed in range(1, 7)},
                        **{f"cb_long_seed{seed}.cbm": long_weight / 2.0 for seed in (11, 29)},
                    },
                    "offset": float(offset),
                    "anchor_mean": anchor,
                    "cap_target": float(target),
                    "ensemble_strategy": f"v9_seed6_{stable_weight:.0%}_plus_v9_450tree_{long_weight:.0%}",
                }
            )
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            output = PROJECT_ROOT / "submissions" / f"submission_issue19_v9_capacity_{int(long_weight * 100)}pct.zip"
            if output.exists():
                output.unlink()
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(package.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(package))
            print(f"생성 완료: {output} offset={offset:.8f}", flush=True)


if __name__ == "__main__":
    main()
