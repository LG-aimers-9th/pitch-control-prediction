"""1012.83점 V14의 NN만 검증된 V16 정규화 NN으로 교체한다."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue24_v14_reference_1012.zip"
NN_DIR = PROJECT_ROOT / "outputs" / "issue26_v16_nn"
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue26_v16_regularized_nn.zip"


NN_FEATURE_FUNCTION = r'''

def add_v16_nn_features(d):
    """V16 NN 전용 교차 피처. 각 행과 train 고정 피처만 사용한다."""
    d = d.copy()
    d["p_recent_accel"] = (d["asof_pitcher_prev1_game_success_rate"]
                           - d["asof_pitcher_prev3_game_success_rate"])
    d["p_medium_accel"] = (d["asof_pitcher_prev3_game_success_rate"]
                           - d["asof_pitcher_prev5_game_success_rate"])
    d["p_recent_spread"] = (d["asof_pitcher_prev1_game_success_rate"]
                            - d["asof_pitcher_prev5_game_success_rate"]).abs()
    d["p_in_reliability"] = d["p_in_n"] / (d["p_in_n"] + 50.0)
    d["b_in_reliability"] = d["b_in_n"] / (d["b_in_n"] + 50.0)
    d["p_reliable_form"] = (d["p_in_reliability"] * d["p_in_success"]
                            + (1-d["p_in_reliability"]) * d["p_lag1_success"])
    d["b_reliable_form"] = (d["b_in_reliability"] * d["b_in_success"]
                            + (1-d["b_in_reliability"]) * d["b_lag1_success"])
    d["p_b_current_gap"] = d["p_reliable_form"] - d["b_reliable_form"]
    d["p_b_lag_gap"] = d["p_lag1_success"] - d["b_lag1_success"]
    d["count_pressure"] = d["balls_before"] - d["strikes_before"]
    centered = d["p_reliable_form"] - 0.5
    d["count_x_p_form"] = d["count_pressure"] * centered
    d["li_x_p_form"] = np.log1p(d["li"].clip(lower=0)) * centered
    d["p_int_x_reliability"] = d["p_int_bh"] * d["p_in_reliability"]
    return d
'''


def patch_script(script):
    marker = "def predict_nn(d, meta):"
    if marker not in script:
        raise RuntimeError("predict_nn marker not found")
    script = script.replace(marker, NN_FEATURE_FUNCTION + "\n" + marker, 1)
    old = "    X_all = X.copy()          # 신경망용: pitcher_id/batter_id 포함 전체"
    new = "    X_all = add_v16_nn_features(X.copy())  # V16 NN 전용 교차 피처 포함"
    if old not in script:
        raise RuntimeError("X_all marker not found")
    return script.replace(old, new, 1)


def main():
    required = [NN_DIR / "nn_meta.json", NN_DIR / "nn_seeds.json"] + [
        NN_DIR / f"nn_s{seed}.npz" for seed in (1, 2, 3, 4, 5)
    ]
    for path in [SOURCE_ZIP] + required:
        if not path.exists():
            raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory(prefix="issue26_v16_") as temp:
        root = Path(temp)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(root)
        for path in required:
            shutil.copy2(path, root / "model" / path.name)
        meta_path = root / "model" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["nn_weight"] = 0.25
        meta["nn_version"] = "v16_regularized_3epoch_adamw_engineered"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        script_path = root / "script.py"
        script_path.write_text(patch_script(script_path.read_text(encoding="utf-8")), encoding="utf-8")
        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root))
    print(f"built {OUTPUT_ZIP} ({OUTPUT_ZIP.stat().st_size/1024/1024:.1f} MiB)")


if __name__ == "__main__":
    main()
