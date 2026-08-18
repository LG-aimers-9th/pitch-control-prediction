"""V0~V6에서 공통으로 사용하는 누수 없는 피처 생성 함수."""

import numpy as np


def build_features(df, version="raw"):
    """원본 행 순서를 유지하면서 버전에 맞는 피처를 생성한다."""
    result = df.copy()
    if version == "raw":
        return result

    result["count_state"] = (
        result["balls_before"].astype(str) + "-" + result["strikes_before"].astype(str)
    )
    result["is_full_count"] = (
        (result["balls_before"] == 3) & (result["strikes_before"] == 2)
    ).astype("int8")
    result["is_two_strike"] = (result["strikes_before"] == 2).astype("int8")
    result["is_three_ball"] = (result["balls_before"] == 3).astype("int8")
    result["is_empty_base"] = (result["num_runners_on"] == 0).astype("int8")
    result["is_risp"] = (
        (result["runner_on_2b"] == 1) | (result["runner_on_3b"] == 1)
    ).astype("int8")
    result["abs_score_diff"] = result["score_diff_pitcher_team"].abs()
    result["is_close_game"] = (result["abs_score_diff"] <= 1).astype("int8")
    result["is_late_inning"] = (result["inning"] >= 7).astype("int8")
    result["log_pitcher_n"] = np.log1p(result["asof_pitcher_n"])
    result["log_batter_n"] = np.log1p(result["asof_batter_n"])
    result["recent_success_trend"] = (
        result["asof_pitcher_prev1_game_success_rate"]
        - result["asof_pitcher_prev5_game_success_rate"]
    )
    result["same_hand_matchup"] = (
        result["pitcher_hand"] == result["batter_hand"]
    ).astype("int8")
    return result
