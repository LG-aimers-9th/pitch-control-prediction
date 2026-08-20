"""V0~V6에서 공통으로 사용하는 누수 없는 피처 생성 함수."""

import numpy as np

ID_COL = "row_id"
REQUIRED_COLUMNS = {"balls_before", "strikes_before", "num_runners_on",
                    "runner_on_2b", "runner_on_3b", "score_diff_pitcher_team",
                    "inning", "asof_pitcher_n", "asof_batter_n",
                    "asof_pitcher_prev1_game_success_rate",
                    "asof_pitcher_prev5_game_success_rate", "pitcher_hand", "batter_hand"}


# 피처 생성 전 버전과 필수 원본 컬럼 검증
def validate_feature_inputs(df, version="raw"):
    """피처 버전과 해당 버전에 필요한 원본 컬럼을 검증한다."""
    if version not in {"raw", "engineered"}:
        raise ValueError("피처 버전은 raw 또는 engineered여야 합니다.")
    if ID_COL not in df.columns:
        raise ValueError("피처 데이터에 row_id 컬럼이 없습니다.")
    if version == "engineered":
        missing = sorted(REQUIRED_COLUMNS - set(df.columns))
        if missing:
            raise ValueError(f"피처 생성에 필요한 컬럼이 없습니다: {missing}")
    return True


# 피처 생성 후 행 수·인덱스·식별자 순서 검증
def validate_feature_integrity(original, featured):
    """피처 생성 전후의 행 수, 인덱스와 row_id 순서를 검증한다."""
    if len(original) != len(featured):
        raise ValueError("피처 생성 전후의 행 수가 다릅니다.")
    if not original.index.equals(featured.index):
        raise ValueError("피처 생성 전후의 인덱스 순서가 다릅니다.")
    if not original[ID_COL].equals(featured[ID_COL]):
        raise ValueError("피처 생성 전후의 row_id 순서가 다릅니다.")
    return True


# 버전에 따른 원본·파생 피처 생성
def build_features(df, version="raw"):
    """원본 행과 row_id 순서를 유지하면서 버전에 맞는 피처를 생성한다.

    Args:
        df: 원본 데이터프레임.
        version: 원본 그대로인 ``raw`` 또는 파생 변수를 추가하는 ``engineered``.
    """
    validate_feature_inputs(df, version)
    result = df.copy(deep=True)
    if version == "raw":
        validate_feature_integrity(df, result)
        return result
    result["count_state"] = result["balls_before"].astype(str) + "-" + result["strikes_before"].astype(str)
    result["is_full_count"] = ((result["balls_before"] == 3) & (result["strikes_before"] == 2)).astype("int8")
    result["is_two_strike"] = (result["strikes_before"] == 2).astype("int8")
    result["is_three_ball"] = (result["balls_before"] == 3).astype("int8")
    result["is_empty_base"] = (result["num_runners_on"] == 0).astype("int8")
    result["is_risp"] = ((result["runner_on_2b"] == 1) | (result["runner_on_3b"] == 1)).astype("int8")
    result["abs_score_diff"] = result["score_diff_pitcher_team"].abs()
    result["is_close_game"] = (result["abs_score_diff"] <= 1).astype("int8")
    result["is_late_inning"] = (result["inning"] >= 7).astype("int8")
    result["log_pitcher_n"] = np.log1p(result["asof_pitcher_n"])
    result["log_batter_n"] = np.log1p(result["asof_batter_n"])
    result["recent_success_trend"] = (result["asof_pitcher_prev1_game_success_rate"] - result["asof_pitcher_prev5_game_success_rate"])
    result["same_hand_matchup"] = (result["pitcher_hand"] == result["batter_hand"]).astype("int8")
    validate_feature_integrity(df, result)
    return result
