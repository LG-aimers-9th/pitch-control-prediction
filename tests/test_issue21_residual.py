"""V11 잔차 교정의 행 독립성과 월 게이트 검사."""

import numpy as np

from scripts.issue21_oof_residual import candidate_score
from scripts.issue22_residual_refinement import reliability_weight


def test_residual_correction_applies_only_through_cutoff_month():
    y = np.array([1, 0, 1])
    baseline = np.array([0.4, 0.6, 0.5])
    correction = np.array([0.2, -0.2, 0.3])
    months = np.array([7, 8, 9])

    _, probability = candidate_score(
        y,
        baseline,
        correction,
        months,
        alpha=0.5,
        month_cutoff=8,
    )

    assert np.allclose(probability, [0.5, 0.5, 0.5])


def test_residual_correction_is_row_independent():
    y = np.array([0, 1])
    baseline = np.array([0.45, 0.55])
    correction = np.array([0.02, -0.03])
    months = np.array([6, 7])

    _, together = candidate_score(y, baseline, correction, months, 0.2, 8)
    separate = np.array(
        [
            candidate_score(y[i:i + 1], baseline[i:i + 1], correction[i:i + 1], months[i:i + 1], 0.2, 8)[1][0]
            for i in range(2)
        ]
    )

    assert np.allclose(together, separate)


def test_soft_100_reliability_is_bounded_and_increases_with_history():
    weights = reliability_weight(np.array([0, 100, 1000]), "soft_100")

    assert np.allclose(weights[:2], [0.5, 0.75])
    assert 0.75 < weights[2] < 1.0
    assert np.all(np.diff(weights) > 0)
