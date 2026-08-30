import json
import zipfile

import pytest

from scripts.issue24_recover_v14 import sha256, validate_reference_zip


def make_zip(path, metadata, extra_name=None):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("script.py", "print('ok')")
        archive.writestr("requirements.txt", "catboost==1.2.10")
        archive.writestr("model/meta.json", json.dumps(metadata))
        if extra_name:
            archive.writestr(extra_name, "bad")


def valid_metadata():
    return {
        "n_seeds": [1, 2, 3, 4, 5, 6],
        "nn_weight": 0.25,
        "offset": -0.0748,
        "feats": ["season"],
    }


def test_validate_reference_zip_accepts_expected_structure(tmp_path):
    path = tmp_path / "v14.zip"
    make_zip(path, valid_metadata())
    result = validate_reference_zip(path, expected_sha256=sha256(path))
    assert result["catboost_seeds"] == [1, 2, 3, 4, 5, 6]
    assert result["nn_weight"] == 0.25


def test_validate_reference_zip_rejects_hash_mismatch(tmp_path):
    path = tmp_path / "v14.zip"
    make_zip(path, valid_metadata())
    with pytest.raises(ValueError, match="SHA-256 불일치"):
        validate_reference_zip(path, expected_sha256="0" * 64)


def test_validate_reference_zip_rejects_macos_artifact(tmp_path):
    path = tmp_path / "v14.zip"
    make_zip(path, valid_metadata(), "__MACOSX/._script.py")
    with pytest.raises(ValueError, match="최상위 구조 불일치|macOS 잔여"):
        validate_reference_zip(path, expected_sha256=sha256(path))
