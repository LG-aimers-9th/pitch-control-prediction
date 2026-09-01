import json
import zipfile

from scripts.issue30_build_v20_submission import build


def test_v20_builder_function_is_callable():
    assert callable(build)


def test_v19_source_has_both_experts():
    from scripts.issue30_build_v20_submission import SOURCE_ZIP
    with zipfile.ZipFile(SOURCE_ZIP) as archive:
        meta = json.loads(archive.read("model/meta.json"))
    assert "residual_transfer" in meta
    assert "residual_lookup" in meta
