import numpy as np

from scripts.issue28_build_v18_submission import patch_script
from scripts.issue28_residual_transfer_search import apply_transfer


def test_transfer_is_gated_by_league_and_month():
    result = apply_transfer(
        [0.5, 0.5, 0.5], [0.1, 0.1, 0.1], [0, 1, 0], [8, 8, 9], 0.25, 8
    )
    assert np.allclose(result, [0.525, 0.5, 0.5])


def test_transfer_is_row_independent():
    one = apply_transfer([0.5], [0.1], [0], [7], 0.25, 8)[0]
    many = apply_transfer([0.5, 0.9], [0.1, -0.4], [0, 0], [7, 7], 0.25, 8)[0]
    assert one == many


def test_v14_patch_adds_regressor_once():
    source = "from catboost import CatBoostClassifier\n" + (
        "    preds = apply_offset(preds, offset)\n"
        "    preds = np.clip(preds, 0.001, 0.999)"
    )
    patched = patch_script(source)
    assert "CatBoostClassifier, CatBoostRegressor" in patched
    assert patched.count("residual_transfer") == 1
