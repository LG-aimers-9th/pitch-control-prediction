"""검증된 V14 tree/deep ensemble에 시간 OOF residual expert를 추가한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue24_v14_reference_1012.zip"
RESIDUAL_MODEL = PROJECT_ROOT / "outputs" / "issue21_residual_final.cbm"
RESIDUAL_META = PROJECT_ROOT / "outputs" / "issue21_residual_result.json"

ANCHOR = '''    preds = apply_offset(preds, offset)
    preds = np.clip(preds, 0.001, 0.999)'''
REPLACEMENT = '''    preds = apply_offset(preds, offset)

    # V18: 2023→2024 시간 OOF에서 독립 검증한 잔차 expert. V14의 tree/deep
    # ensemble이 만든 확률과 행 자체 피처만 사용하며 평가 행 간 집계는 없다.
    residual = meta.get("residual_transfer")
    if residual:
        X_residual = X_all.copy()
        X_residual["baseline_probability"] = preds
        base = np.clip(preds, 1e-6, 1 - 1e-6)
        X_residual["baseline_logit"] = np.log(base / (1.0 - base))
        X_residual["baseline_uncertainty"] = base * (1.0 - base)
        model = CatBoostRegressor()
        model.load_model(os.path.join(MODEL_DIR, residual["filename"]))
        correction = model.predict(X_residual[residual["feature_columns"]])
        gate = ((X_residual["game_type"].to_numpy() == 0)
                & (X_residual["game_month"].to_numpy() <= int(residual["month_cutoff"])))
        preds[gate] += float(residual["alpha"]) * correction[gate]

    preds = np.clip(preds, 0.001, 0.999)'''


def patch_script(script: str) -> str:
    if script.count(ANCHOR) != 1:
        raise ValueError("V14 보정 위치를 유일하게 찾지 못했습니다.")
    script = script.replace(
        "from catboost import CatBoostClassifier",
        "from catboost import CatBoostClassifier, CatBoostRegressor",
    )
    return script.replace(ANCHOR, REPLACEMENT)


def build(alpha: float, month_cutoff: int, suffix: str):
    result = json.loads(RESIDUAL_META.read_text(encoding="utf-8"))
    output = PROJECT_ROOT / "submissions" / f"submission_issue28_v18_{suffix}.zip"
    with tempfile.TemporaryDirectory(prefix="issue28_v18_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        filename = "residual_transfer_v18.cbm"
        shutil.copy2(RESIDUAL_MODEL, package / "model" / filename)
        meta_path = package / "model" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["residual_transfer"] = {
            "filename": filename,
            "feature_columns": result["feature_columns"],
            "alpha": float(alpha),
            "month_cutoff": int(month_cutoff),
            "training": "2023_to_2024_time_oof_transfer",
            "row_independent": True,
        }
        meta["ensemble_strategy"] = (
            "v18_six_catboost_five_nn_plus_time_oof_residual_expert"
        )
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        script_path = package / "script.py"
        script_path.write_text(
            patch_script(script_path.read_text(encoding="utf-8")), encoding="utf-8"
        )
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package))
    print(f"생성 완료: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--month-cutoff", type=int, default=8)
    parser.add_argument("--suffix", default="recommended")
    args = parser.parse_args()
    build(args.alpha, args.month_cutoff, args.suffix)


if __name__ == "__main__":
    main()
