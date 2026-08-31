"""V18에 OOF 계층 residual lookup expert를 추가한 V19 ZIP 생성기."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue28_v18_recommended.zip"
LOOKUP_JSON = PROJECT_ROOT / "outputs" / "issue29_lookup.json"
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue29_v19_mixture_lookup.zip"

ANCHOR = '''    preds = np.clip(preds, 0.001, 0.999)
    print(f"calibrated mean={preds.mean():.5f} (offset={offset:.5f}, "
          f"train-only target={meta.get('target_2025', float('nan')):.5f})"'''
REPLACEMENT = '''    # V19: 계층형 platoon residual lookup. 표는 2023/2024 시간 OOF 잔차만
    # 사용해 생성됐고, 각 행은 자신의 key만 조회한다.
    lookup = meta.get("residual_lookup")
    if lookup:
        table_data = json.load(open(os.path.join(MODEL_DIR, lookup["filename"])))
        global_mean = float(table_data["global_mean"])
        correction = np.full(len(X_all), global_mean, dtype=np.float64)
        covered = np.zeros(len(X_all), dtype=bool)
        for table in table_data["tables"]:
            columns = table["columns"]
            values = table["values"]
            key_values = X_all[columns].to_numpy()
            row_keys = [
                "|".join("NA" if pd.isna(value) else str(int(value)) for value in row)
                for row in key_values
            ]
            for i, row_key in enumerate(row_keys):
                if covered[i]:
                    continue
                pair = values.get(row_key)
                if pair is None or int(pair[1]) < int(table_data["min_count"]):
                    continue
                correction[i] = (float(pair[0]) + float(table_data["prior_strength"]) * global_mean) / (float(pair[1]) + float(table_data["prior_strength"]))
                covered[i] = True
        gate = ((X_all["game_type"].to_numpy() == 0)
                & (X_all["game_month"].to_numpy() <= int(lookup["month_cutoff"])))
        preds[gate] += float(lookup["alpha"]) * correction[gate]

    preds = np.clip(preds, 0.001, 0.999)
    print(f"calibrated mean={preds.mean():.5f} (offset={offset:.5f}, "
          f"train-only target={meta.get('target_2025', float('nan')):.5f})"'''


def main():
    with tempfile.TemporaryDirectory(prefix="issue29_v19_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        shutil.copy2(LOOKUP_JSON, package / "model" / "residual_lookup_v19.json")
        meta_path = package / "model" / "meta.json"
        import json
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["residual_lookup"] = {
            "filename": "residual_lookup_v19.json",
            "alpha": 0.15,
            "month_cutoff": 8,
            "row_independent": True,
        }
        meta["ensemble_strategy"] = "v19_v18_plus_oof_hierarchical_platoon_residual_lookup"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        script_path = package / "script.py"
        script = script_path.read_text(encoding="utf-8")
        if script.count(ANCHOR) != 1:
            raise ValueError("V18 보정 위치를 찾지 못했습니다.")
        script = script.replace(
            "from catboost import CatBoostClassifier, CatBoostRegressor",
            "from catboost import CatBoostClassifier, CatBoostRegressor",
        )
        script_path.write_text(script.replace(ANCHOR, REPLACEMENT), encoding="utf-8")
        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package))
    print(f"생성 완료: {OUTPUT_ZIP}")


if __name__ == "__main__":
    main()
