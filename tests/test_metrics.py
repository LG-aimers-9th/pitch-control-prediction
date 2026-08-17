import numpy as np

from src.metrics import brier_score, brier_skill_score


def test_perfect_prediction():
    y = np.array([0, 1, 0, 1])
    assert brier_score(y, y) == 0.0
    assert brier_skill_score(y, y) == 100000.0


def test_constant_mean_is_zero_skill():
    y = np.array([0, 1, 0, 1])
    pred = np.full(len(y), y.mean())
    assert np.isclose(brier_skill_score(y, pred), 0.0)
