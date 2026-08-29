"""실전 1012.83을 기록한 V14 ZIP을 해시 검증 후 복구한다."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ZIP = PROJECT_ROOT / "submissions" / "submission_issue24_v14_reference_1012.zip"
EXPECTED_SHA256 = "a23977f07f32c739cd2e25f06802312d33f720b8b33f6d738a87e2088e930a83"
REQUIRED_TOP_LEVEL = {"model", "script.py", "requirements.txt"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_reference_zip(path, expected_sha256=EXPECTED_SHA256):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha256 = sha256(path)
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise ValueError(f"V14 SHA-256 불일치: {actual_sha256}")
    with zipfile.ZipFile(path) as archive:
        bad_file = archive.testzip()
        if bad_file:
            raise ValueError(f"손상된 ZIP 항목: {bad_file}")
        names = archive.namelist()
        top_level = {name.rstrip("/").split("/", 1)[0] for name in names}
        if top_level != REQUIRED_TOP_LEVEL:
            raise ValueError(f"V14 최상위 구조 불일치: {sorted(top_level)}")
        if any("__MACOSX" in name or name.endswith(".DS_Store") for name in names):
            raise ValueError("V14 ZIP에 macOS 잔여 파일이 있습니다.")
        metadata = json.loads(archive.read("model/meta.json"))
    if metadata.get("n_seeds") != [1, 2, 3, 4, 5, 6]:
        raise ValueError("CatBoost 6시드 구성이 아닙니다.")
    if float(metadata.get("nn_weight", -1)) != 0.25:
        raise ValueError("NN 혼합 가중치가 0.25가 아닙니다.")
    return {
        "sha256": actual_sha256,
        "catboost_seeds": metadata["n_seeds"],
        "nn_weight": metadata["nn_weight"],
        "offset": metadata["offset"],
        "feature_count": len(metadata["feats"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="기존 submit_v14.zip 경로")
    args = parser.parse_args()
    result = validate_reference_zip(args.source)
    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source, OUTPUT_ZIP)
    if sha256(OUTPUT_ZIP) != result["sha256"]:
        raise RuntimeError("복사 후 V14 해시가 달라졌습니다.")
    print(json.dumps({"output": str(OUTPUT_ZIP), **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
