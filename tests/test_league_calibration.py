import numpy as np
import pytest

from src.league_calibration import (
    apply_fixed_league_shifts,
    mean_preserving_league_shifts,
)


def test_mean_preserving_shifts_hit_shrunk_gap():
    regular_shift, futures_shift = mean_preserving_league_shifts(
        observed_gap=0.030,
        predicted_gap=0.015,
        futures_share=0.12,
        shrinkage=0.75,
    )
    assert np.isclose(0.88 * regular_shift + 0.12 * futures_shift, 0.0)
    assert np.isclose(regular_shift - futures_shift, 0.75 * 0.015)


def test_apply_fixed_shifts_is_row_independent_under_shuffle():
    probability = np.array([0.42, 0.51, 0.63, 0.48])
    league = np.array(["R", "F", "R", "F"])
    expected = apply_fixed_league_shifts(probability, league, 0.002, -0.011)
    order = np.array([2, 0, 3, 1])
    shuffled = apply_fixed_league_shifts(
        probability[order], league[order], 0.002, -0.011
    )
    assert np.array_equal(shuffled, expected[order])


def test_single_row_prediction_matches_batch_prediction():
    probability = np.array([0.42, 0.51, 0.63])
    league = np.array(["R", "F", "R"])
    batch = apply_fixed_league_shifts(probability, league, 0.002, -0.011)
    singles = np.array(
        [
            apply_fixed_league_shifts([p], [g], 0.002, -0.011)[0]
            for p, g in zip(probability, league)
        ]
    )
    assert np.array_equal(batch, singles)


def test_invalid_league_is_rejected():
    with pytest.raises(ValueError, match="알 수 없는 game_type"):
        apply_fixed_league_shifts([0.5], ["X"], 0.002, -0.011)
