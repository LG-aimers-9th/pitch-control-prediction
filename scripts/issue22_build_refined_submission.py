"""V12 seed·강도·월·투수 신뢰도 통합 잔차 교정 제출을 생성한다."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue19_v9_capacity_blend.zip"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue22_residual_refinement.json"
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue22_v12_residual_refined.zip"

ANCHOR = '''    preds = apply_offset(preds, offset)
    preds = np.clip(preds, 0.001, 0.999)'''

REPLACEMENT = '''    preds = apply_offset(preds, offset)

    # 두 시간 OOF 잔차 모델을 평균하고, 투수 누적 표본 신뢰도와 월 게이트를
    # 행별 고정 규칙으로 적용한다. test의 다른 행은 전혀 참조하지 않는다.
    residual = meta.get("residual_refinement")
    if residual:
        residual_features = list(residual["feature_columns"])
        X_residual = X.copy()
        X_residual["baseline_probability"] = preds
        base = np.clip(preds, 1e-6, 1 - 1e-6)
        X_residual["baseline_logit"] = np.log(base / (1.0 - base))
        X_residual["baseline_uncertainty"] = base * (1.0 - base)
        correction = np.zeros(len(X_residual), dtype=np.float64)
        for filename in residual["filenames"]:
            residual_model = CatBoostRegressor()
            residual_model.load_model(os.path.join(MODEL_DIR, filename))
            correction += residual_model.predict(X_residual[residual_features])
        correction /= max(len(residual["filenames"]), 1)
        pitcher_n = np.clip(X_residual["asof_pitcher_n"].to_numpy(float), 0.0, None)
        reliability = 0.50 + 0.50 * pitcher_n / (pitcher_n + 100.0)
        gate = ((X_residual["game_type"].to_numpy() == 0)
                & (X_residual["game_month"].to_numpy() <= int(residual["month_cutoff"])))
        preds[gate] += (float(residual["alpha"]) * correction[gate]
                        * reliability[gate])

    preds = np.clip(preds, 0.001, 0.999)'''


def main():
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    best = result["best"]
    selected_seeds = result["seeds"][: int(best["seed_count"])]
    with tempfile.TemporaryDirectory(prefix="issue22_refined_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        model_dir = package / "model"
        filenames = []
        for seed in selected_seeds:
            filename = f"residual_v12_seed{seed}.cbm"
            shutil.copy2(
                PROJECT_ROOT / "outputs" / f"issue22_residual_seed{seed}.cbm",
                model_dir / filename,
            )
            filenames.append(filename)

        meta_path = model_dir / "meta.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["residual_refinement"] = {
            "filenames": filenames,
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
            "alpha": float(best["alpha"]),
            "month_cutoff": int(best["month_cutoff"]),
            "reliability_mode": best["reliability_mode"],
            "league": "R",
            "training": "2023_and_2024_time_oof_only",
        }
        metadata["ensemble_strategy"] = (
            "v12_991_base_plus_two_seed_oof_residual_soft100_month8"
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
