"""V16 NN 피처·Trackman 시간 안전성·제출 패치 검사."""

import numpy as np
import pandas as pd
import pytest

from scripts.issue26_build_v16_submission import patch_script
from scripts.issue26_nn_optimization_search import ENGINEERED_COLUMNS, add_nn_features
from scripts.issue26_trackman_feature_search import METRICS, build_temporal_features


def feature_frame():
    return pd.DataFrame({
        "asof_pitcher_prev1_game_success_rate": [0.6],
        "asof_pitcher_prev3_game_success_rate": [0.55],
        "asof_pitcher_prev5_game_success_rate": [0.5],
        "p_in_n": [50.0], "b_in_n": [150.0],
        "p_in_success": [0.6], "b_in_success": [0.4],
        "p_lag1_success": [0.5], "b_lag1_success": [0.45],
        "balls_before": [3], "strikes_before": [1], "li": [2.0], "p_int_bh": [0.02],
    })


def test_engineered_features_are_row_local_and_finite():
    result = add_nn_features(feature_frame())
    assert set(ENGINEERED_COLUMNS) <= set(result.columns)
    assert np.isfinite(result[ENGINEERED_COLUMNS].to_numpy()).all()
    assert result.loc[0, "p_in_reliability"] == 0.5
    assert result.loc[0, "p_recent_accel"] == pytest.approx(0.05)


def test_trackman_features_only_use_prior_seasons():
    rows = []
    for season, value in ((2023, 100.0), (2024, 999.0)):
        row = {
            "pitcher_trackman_id": 7, "season": season,
            "pitch_type_group": "fastball",
        }
        row.update({metric: value for metric in METRICS})
        rows.append(row)
    trackman = pd.DataFrame(rows)
    mapping = pd.DataFrame({
        "pitcher_id": [10], "pitcher_trackman_id": [7], "score": [1.2], "margin": [0.3]
    })
    features = build_temporal_features(mapping, trackman, [2024], threshold=0.9)
    assert features.loc[0, "tm_rel_speed_last"] == 100.0


def test_submission_patch_adds_v16_features_before_nn():
    source = """def predict_nn(d, meta):
    return d

def main():
    X_all = X.copy()          # 신경망용: pitcher_id/batter_id 포함 전체
"""
    patched = patch_script(source)
    assert "def add_v16_nn_features" in patched
    assert "X_all = add_v16_nn_features(X.copy())" in patched
