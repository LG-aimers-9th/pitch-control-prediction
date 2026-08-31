import numpy as np
import pandas as pd

from scripts.issue27_v17_linear_calibration import add_calibration_features


def test_calibration_reliability_is_bounded_and_monotonic():
    frame = pd.DataFrame({
        "asof_pitcher_n": [0, 100, 1000], "asof_batter_n": [0, 50, 500],
        "asof_pitcher_pitchmix_n": [0, 10, 100], "pitcher_hand": [0, 0, 1],
        "batter_hand": [0, 1, 1],
    })
    result = add_calibration_features(frame)
    assert np.all((result.calib_pitcher_reliability >= 0) & (result.calib_pitcher_reliability < 1))
    assert result.calib_pitcher_reliability.is_monotonic_increasing
    assert result.calib_batter_reliability.is_monotonic_increasing


def test_calibration_features_do_not_use_other_rows():
    one = pd.DataFrame({"asof_pitcher_n": [100], "asof_batter_n": [25], "asof_pitcher_pitchmix_n": [10], "pitcher_hand": [0], "batter_hand": [1]})
    many = pd.concat([one, pd.DataFrame({"asof_pitcher_n": [9999], "asof_batter_n": [9999], "asof_pitcher_pitchmix_n": [9999], "pitcher_hand": [1], "batter_hand": [1]})], ignore_index=True)
    expected = add_calibration_features(one).iloc[0]
    actual = add_calibration_features(many).iloc[0]
    assert expected.equals(actual)
