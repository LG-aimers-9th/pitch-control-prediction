import numpy as np
import pandas as pd

from src.modeling import blend_predictions, make_temporal_folds
from src.utils import brier_score, brier_skill_score, validate_submission


def test_metrics():
    y = np.array([0, 1, 0, 1])
    assert brier_score(y, y) == 0.0
    assert brier_skill_score(y, y) == 100000.0
    assert np.isclose(brier_skill_score(y, np.full(len(y), y.mean())), 0.0)


def test_temporal_folds_only_use_past():
    df = pd.DataFrame({"season": [2019, 2020, 2021, 2022, 2023]})
    for train_idx, valid_idx in make_temporal_folds(df):
        assert df.iloc[train_idx]["season"].max() < df.iloc[valid_idx]["season"].min()


def test_blend_and_submission():
    pred = blend_predictions([0.2, 0.8], [0.4, 0.6], 0.5)
    test = pd.DataFrame({"row_id": ["a", "b"]})
    submission = pd.DataFrame({"row_id": ["a", "b"], "control_success": pred})
    assert validate_submission(submission, test)
