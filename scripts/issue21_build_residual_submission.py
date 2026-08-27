"""991점 V11에 시간 OOF 잔차 교정 모델을 추가한 제출 ZIP을 생성한다."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue19_v9_capacity_blend.zip"
RESIDUAL_MODEL = PROJECT_ROOT / "outputs" / "issue21_residual_final.cbm"
RESIDUAL_RESULT = PROJECT_ROOT / "outputs" / "issue21_residual_result.json"
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue21_v11_oof_residual.zip"

ANCHOR = '''    preds = apply_offset(preds, offset)
    preds = np.clip(preds, 0.001, 0.999)'''

REPLACEMENT = '''    preds = apply_offset(preds, offset)

    # 시간 OOF에서 학습한 고정 잔차 모델. test의 다른 행이나 집계를 사용하지 않고
    # 각 행의 원본·V9 피처와 이미 계산된 기준 확률만으로 교정한다.
    residual = meta.get("residual_correction")
    if residual:
        residual_features = list(residual["feature_columns"])
        X_residual = X.copy()
        X_residual["baseline_probability"] = preds
        base = np.clip(preds, 1e-6, 1 - 1e-6)
        X_residual["baseline_logit"] = np.log(base / (1.0 - base))
        X_residual["baseline_uncertainty"] = base * (1.0 - base)
        residual_model = CatBoostRegressor()
        residual_model.load_model(os.path.join(MODEL_DIR, residual["filename"]))
        correction = residual_model.predict(X_residual[residual_features])
        gate = ((X_residual["game_type"].to_numpy() == 0)
                & (X_residual["game_month"].to_numpy() <= int(residual["month_cutoff"])))
        preds[gate] += float(residual["alpha"]) * correction[gate]

    preds = np.clip(preds, 0.001, 0.999)'''


def main():
    result = json.loads(RESIDUAL_RESULT.read_text(encoding="utf-8"))
    best = result["best"]
    with tempfile.TemporaryDirectory(prefix="issue21_residual_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        model_dir = package / "model"
        filename = "residual_v11.cbm"
        shutil.copy2(RESIDUAL_MODEL, model_dir / filename)

        meta_path = model_dir / "meta.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["residual_correction"] = {
            "filename": filename,
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
            "alpha": float(best["alpha"]),
            "month_cutoff": int(best["month_cutoff"]),
            "league": "R",
            "training": "2023_and_2024_time_oof_only",
        }
        metadata["ensemble_strategy"] = (
            "v11_991_baseline_plus_time_oof_residual_r_league_month_3_to_8"
        )
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        script_path = package / "script.py"
        script = script_path.read_text(encoding="utf-8")
        if ANCHOR not in script:
            raise ValueError("기준 추론 코드의 보정 위치를 찾지 못했습니다.")
        script = script.replace(
            "from catboost import CatBoostClassifier",
            "from catboost import CatBoostClassifier, CatBoostRegressor",
        )
        script_path.write_text(script.replace(ANCHOR, REPLACEMENT), encoding="utf-8")

        if OUTPUT_ZIP.exists():
            OUTPUT_ZIP.unlink()
        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package))
    print(f"생성 완료: {OUTPUT_ZIP}")


if __name__ == "__main__":
    main()
