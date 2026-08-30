"""V15 FM 제출 패치의 안전장치 검사."""

from scripts.issue25_build_factorization_submission import patch_inference


def minimal_v14_script():
    return """from catboost import CatBoostClassifier

def apply_offset(p, offset):
    return p

def main():
    offset = float(meta.get(\"offset\", 0.0))
    preds = apply_offset(preds, offset)
    preds = np.clip(preds, 0.001, 0.999)
"""


def test_patch_adds_sparse_fm_and_r_only_gate():
    patched = patch_inference(minimal_v14_script())
    assert "from scipy import sparse" in patched
    assert "def predict_fm" in patched
    assert 'r_gate = X_all["game_type"].to_numpy() == 0' in patched
    assert "preds[r_gate]" in patched


def test_patch_preserves_f_league_path():
    patched = patch_inference(minimal_v14_script())
    assert "no R rows; V14 predictions preserved" in patched
    assert "preds = apply_offset(preds, offset)" in patched
    assert patched.index("preds = apply_offset(preds, offset)") < patched.index("fm_weight =")
