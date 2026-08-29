"""V14(1012점)에 R리그 전용 FM을 결합한 V15 제출 ZIP 두 개를 만든다."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue24_v14_reference_1012.zip"
FM_MODEL = PROJECT_ROOT / "outputs" / "issue25_fm.npz"
FM_META = PROJECT_ROOT / "outputs" / "issue25_fm_meta.json"
OUTPUTS = {
    0.10: PROJECT_ROOT / "submissions" / "submission_issue25_v15_fm10.zip",
    0.20: PROJECT_ROOT / "submissions" / "submission_issue25_v15_fm20_challenge.zip",
}


FM_FUNCTION = r'''

def predict_fm(d, meta):
    """V15: train 고정 가중치로 각 행을 독립 추론하는 sparse FM."""
    fm_meta = json.load(open(os.path.join(MODEL_DIR, meta["fm_meta_file"])))
    weights = np.load(os.path.join(MODEL_DIR, meta["fm_model_file"]))
    rows, cols = [], []
    offset = 0
    n_rows = len(d)
    for c, values in zip(fm_meta["cats"], fm_meta["categories"]):
        mapping = {str(value): i for i, value in enumerate(values)}
        codes = d[c].astype(str).map(mapping).fillna(-1).to_numpy(np.int64)
        valid = codes >= 0
        rows.append(np.nonzero(valid)[0])
        cols.append(offset + codes[valid])
        offset += len(values)
    if rows:
        row_index = np.concatenate(rows)
        col_index = np.concatenate(cols)
        cat = sparse.csr_matrix(
            (np.ones(len(row_index), dtype=np.float32), (row_index, col_index)),
            shape=(n_rows, offset), dtype=np.float32)
    else:
        cat = sparse.csr_matrix((n_rows, offset), dtype=np.float32)
    numeric = d[fm_meta["numeric_columns"]].to_numpy(np.float32)
    numeric = np.nan_to_num(
        (numeric - weights["num_mean"]) / weights["num_scale"],
        nan=0.0, posinf=0.0, neginf=0.0)
    numeric = np.clip(numeric, -5.0, 5.0)
    matrix = sparse.hstack([cat, sparse.csr_matrix(numeric)], format="csr")
    linear = float(weights["bias"]) + np.asarray(matrix @ weights["linear"]).ravel()
    projected = matrix @ weights["factor"]
    squared = matrix.multiply(matrix) @ (weights["factor"] * weights["factor"])
    interaction = 0.5 * np.sum(projected * projected - squared, axis=1)
    logits = np.clip(linear + interaction, -20.0, 20.0)
    raw = 1.0 / (1.0 + np.exp(-logits))
    return apply_offset(raw, float(weights["fm_offset"]))
'''


def patch_inference(script):
    script = script.replace(
        "from catboost import CatBoostClassifier\n",
        "from catboost import CatBoostClassifier\nfrom scipy import sparse\n",
        1,
    )
    marker = "\ndef apply_offset(p, offset):"
    if marker not in script:
        raise RuntimeError("V14 script에서 apply_offset 위치를 찾지 못했습니다")
    script = script.replace(marker, FM_FUNCTION + marker, 1)
    old = """    preds = apply_offset(preds, offset)\n    preds = np.clip(preds, 0.001, 0.999)"""
    new = """    preds = apply_offset(preds, offset)\n\n    # V15: 시간 fold 양쪽에서 개선된 R리그에만 FM을 적용하고 F는 V14 그대로 둔다.\n    fm_weight = float(meta.get(\"fm_weight\", 0.0))\n    if fm_weight > 0:\n        fm_probability = predict_fm(X_all, meta)\n        r_gate = X_all[\"game_type\"].to_numpy() == 0\n        preds[r_gate] = ((1.0 - fm_weight) * preds[r_gate]\n                         + fm_weight * fm_probability[r_gate])\n        if r_gate.any():\n            print(f\"fm pred mean={fm_probability[r_gate].mean():.5f} \"\n                  f\"R-only blend w={fm_weight}\")\n        else:\n            print(f\"no R rows; V14 predictions preserved (fm w={fm_weight})\")\n    preds = np.clip(preds, 0.001, 0.999)"""
    if old not in script:
        raise RuntimeError("V14 script에서 보정 블록을 찾지 못했습니다")
    return script.replace(old, new, 1)


def build_one(weight, destination):
    with tempfile.TemporaryDirectory(prefix="issue25_v15_") as temp_dir:
        root = Path(temp_dir)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(root)
        shutil.copy2(FM_MODEL, root / "model" / FM_MODEL.name)
        shutil.copy2(FM_META, root / "model" / FM_META.name)
        meta_path = root / "model" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.update(
            fm_weight=weight,
            fm_league="R",
            fm_model_file=FM_MODEL.name,
            fm_meta_file=FM_META.name,
        )
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        script_path = root / "script.py"
        script_path.write_text(
            patch_inference(script_path.read_text(encoding="utf-8")), encoding="utf-8"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root))
    print(f"built {destination.name} ({destination.stat().st_size / 1024 / 1024:.1f} MiB)")


def main():
    for required in (SOURCE_ZIP, FM_MODEL, FM_META):
        if not required.exists():
            raise FileNotFoundError(required)
    for weight, destination in OUTPUTS.items():
        build_one(weight, destination)


if __name__ == "__main__":
    main()
