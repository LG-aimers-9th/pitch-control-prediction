"""동일 해시의 submission7(V11)에서 V17 제출 ZIP을 만든다."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue21_v11_oof_residual.zip"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue27_v17_linear_calibration.json"
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue27_v17_linear_calibrated.zip"

ANCHOR = "    preds = np.clip(preds, 0.001, 0.999)"
REPLACEMENT = '''    # 강정규화 선형 잔차 보정. 계수·정규화 상수는 2024 OOF에서 고정했으며
    # 각 행만 사용하므로 평가 행 간 집계나 순서 의존성이 없다.
    calibration = meta.get("linear_calibration")
    if calibration:
        X_cal = X_residual.copy() if residual else X.copy()
        base = np.clip(preds, 1e-6, 1 - 1e-6)
        X_cal["baseline_logit"] = np.log(base / (1.0 - base))
        X_cal["baseline_uncertainty"] = base * (1.0 - base)
        X_cal["calib_pitcher_reliability"] = (
            X_cal["asof_pitcher_n"] / (X_cal["asof_pitcher_n"] + 100.0)
        )
        X_cal["calib_batter_reliability"] = (
            X_cal["asof_batter_n"] / (X_cal["asof_batter_n"] + 100.0)
        )
        X_cal["calib_hand_same"] = (
            X_cal["pitcher_hand"].astype(int) == X_cal["batter_hand"].astype(int)
        ).astype(float)
        X_cal["calib_log_pitchmix_n"] = np.log1p(
            X_cal["asof_pitcher_pitchmix_n"].clip(lower=0).fillna(0)
        )
        features = calibration["features"]
        for column in features:
            if column.endswith("_rate") or "game_success_rate" in column:
                X_cal[column] = X_cal[column].fillna(0.5)
        means = np.array([calibration["means"][c] for c in features], dtype=float)
        scales = np.array([calibration["scales"][c] for c in features], dtype=float)
        values = X_cal[features].to_numpy(float)
        values = np.where(np.isfinite(values), values, means)
        coefficients = np.asarray(calibration["coefficients"], dtype=float)
        correction = ((values - means) / scales).dot(coefficients)
        regular_gate = X_cal["game_type"].to_numpy() == 0
        preds[regular_gate] += float(calibration["weight"]) * correction[regular_gate]

    preds = np.clip(preds, 0.001, 0.999)'''


def main():
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="issue27_v17_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        meta_path = package / "model" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["linear_calibration"] = {
            key: result[key] for key in (
                "features", "means", "scales", "coefficients", "weight",
                "ridge_alpha", "row_independent",
            )
        }
        meta["ensemble_strategy"] = "v17_v11_plus_time_oof_regularized_linear_calibration"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        script_path = package / "script.py"
        script = script_path.read_text(encoding="utf-8")
        if script.count(ANCHOR) != 1:
            raise ValueError("V11 추론 코드의 보정 위치를 유일하게 찾지 못했습니다.")
        script_path.write_text(script.replace(ANCHOR, REPLACEMENT), encoding="utf-8")
        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package))
    print(f"생성 완료: {OUTPUT_ZIP}")


if __name__ == "__main__":
    main()
