"""V12 ZIP에 고정 R/F 리그 보정을 추가해 V13 제출 후보를 생성한다."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue22_v12_residual_refined.zip"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue23_league_calibration.json"
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue23_v13_league_calibrated.zip"

ANCHOR = """    preds = np.clip(preds, 0.001, 0.999)
    print(f\"calibrated mean={preds.mean():.5f} (offset={offset:.5f}, \"
          f\"train-only target={meta.get('target_2025', float('nan')):.5f})\")"""

REPLACEMENT = """    # V13: 학습 데이터에서 사전 확정한 R/F 고정 확률 보정.
    # 각 행의 game_type만 조회하므로 test의 다른 행이나 분포를 사용하지 않는다.
    league = meta.get("league_calibration")
    if league:
        game_type = X["game_type"].to_numpy()
        league_shift = np.where(
            game_type == 0,
            float(league["regular_shift"]),
            float(league["futures_shift"]),
        )
        preds = preds + league_shift

    preds = np.clip(preds, 0.001, 0.999)
    print(f"calibrated mean={preds.mean():.5f} (offset={offset:.5f}, "
          f"train-only target={meta.get('target_2025', float('nan')):.5f})")"""


def main():
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="issue23_league_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)

        meta_path = package / "model" / "meta.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["league_calibration"] = {
            "regular_shift": float(result["regular_shift"]),
            "futures_shift": float(result["futures_shift"]),
            "shrinkage": float(result["shrinkage"]),
            "source": "2023_gap_and_2024_train_predictions",
            "row_independent": True,
        }
        metadata["ensemble_strategy"] = "v13_v12_plus_shrunk_fixed_league_gap"
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        script_path = package / "script.py"
        script = script_path.read_text(encoding="utf-8")
        if ANCHOR not in script:
            raise ValueError("V12 추론 코드의 최종 보정 위치를 찾지 못했습니다.")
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
