"""V0~V6에서 공통으로 사용하는 누수 없는 피처 생성 함수."""

import numpy as np


ID_COL = "row_id"

# 이슈 4에서 비교할 누적 피처 버전 순서
FEATURE_VERSION_ORDER = (
    "raw",
    "v2_a_count",
    "v2_b_runners",
    "v2_c_pressure",
    "v2_d_recent",
    "v2_e_experience_matchup",
)

# 피처 그룹별 생성에 필요한 원본 컬럼 목록
FEATURE_GROUP_REQUIRED_COLUMNS = {
    "count": {
        "balls_before",
        "strikes_before",
    },
    "runners": {
        "runner_on_1b",
        "runner_on_2b",
        "runner_on_3b",
        "num_runners_on",
    },
    "pressure": {
        "score_diff_pitcher_team",
        "inning",
        "li",
    },
    "recent": {
        "asof_pitcher_prev1_game_success_rate",
        "asof_pitcher_prev3_game_success_rate",
        "asof_pitcher_prev5_game_success_rate",
        "asof_pitcher_prev1_game_middle_rate",
        "asof_pitcher_prev3_game_middle_rate",
        "asof_pitcher_prev5_game_middle_rate",
    },
    "experience_matchup": {
        "asof_pitcher_n",
        "asof_batter_n",
        "asof_pitcher_pitchmix_n",
        "asof_pitcher_fastball_rate",
        "asof_pitcher_breaking_rate",
        "asof_pitcher_offspeed_rate",
        "pitcher_hand",
        "batter_hand",
    },
}

# 버전별로 누적 적용할 피처 그룹 목록
VERSION_FEATURE_GROUPS = {
    "raw": (),
    "v2_a_count": ("count",),
    "v2_b_runners": ("count", "runners"),
    "v2_c_pressure": ("count", "runners", "pressure"),
    "v2_d_recent": ("count", "runners", "pressure", "recent"),
    "v2_e_experience_matchup": (
        "count",
        "runners",
        "pressure",
        "recent",
        "experience_matchup",
    ),
    # 기존 이슈 2 코드와의 하위 호환을 위한 전체 피처 별칭
    "engineered": (
        "count",
        "runners",
        "pressure",
        "recent",
        "experience_matchup",
    ),
    # 실험 완료 후 채택 그룹을 고정하는 최종 피처 버전
    "best": ("experience_matchup",),
}

SUPPORTED_FEATURE_GROUPS = tuple(FEATURE_GROUP_REQUIRED_COLUMNS)


# 선택한 피처 그룹에 필요한 원본 컬럼 집합 계산
def required_columns_for_groups(feature_groups):
    """피처 그룹 목록을 생성하는 데 필요한 원본 컬럼 집합을 반환한다."""
    required_columns = {ID_COL}
    for feature_group in feature_groups:
        required_columns.update(FEATURE_GROUP_REQUIRED_COLUMNS[feature_group])
    return required_columns


# 피처 생성 전 버전과 필수 원본 컬럼 검증
def validate_feature_inputs(df, version="raw"):
    """피처 버전과 해당 버전에 필요한 원본 컬럼을 검증한다."""
    if version not in VERSION_FEATURE_GROUPS:
        supported_versions = ", ".join(VERSION_FEATURE_GROUPS)
        raise ValueError(f"지원하지 않는 피처 버전입니다: {version}. 사용 가능: {supported_versions}")

    required_columns = required_columns_for_groups(VERSION_FEATURE_GROUPS[version])
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"피처 생성에 필요한 컬럼이 없습니다: {missing_columns}")
    return True


# 사용자 지정 피처 그룹 목록과 필수 원본 컬럼 검증
def validate_feature_group_inputs(df, feature_groups):
    """순차 피처 선택에서 사용할 그룹 이름과 필수 컬럼을 검증한다."""
    feature_groups = tuple(feature_groups)
    unknown_groups = sorted(set(feature_groups) - set(SUPPORTED_FEATURE_GROUPS))
    if unknown_groups:
        raise ValueError(f"지원하지 않는 피처 그룹입니다: {unknown_groups}")
    if len(set(feature_groups)) != len(feature_groups):
        raise ValueError("피처 그룹 목록에 중복 값이 있습니다.")

    required_columns = required_columns_for_groups(feature_groups)
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"피처 생성에 필요한 컬럼이 없습니다: {missing_columns}")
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


# V2-A 볼·스트라이크 카운트 상황 피처 생성
def add_count_features(df):
    """현재 투구 전 카운트를 전략적 상황 피처로 변환한다."""
    result = df.copy()
    balls = result["balls_before"]
    strikes = result["strikes_before"]

    result["count_state"] = balls.astype(str) + "-" + strikes.astype(str)
    result["is_full_count"] = ((balls == 3) & (strikes == 2)).astype("int8")
    result["is_two_strike"] = (strikes == 2).astype("int8")
    result["is_three_ball"] = (balls == 3).astype("int8")
    result["is_pitcher_ahead"] = (
        ((balls == 0) & strikes.isin([1, 2]))
        | ((balls == 1) & (strikes == 2))
    ).astype("int8")
    result["is_batter_ahead"] = (
        ((balls == 1) & (strikes == 0))
        | ((balls == 2) & strikes.isin([0, 1]))
        | ((balls == 3) & strikes.isin([0, 1]))
    ).astype("int8")
    return result


# V2-B 주자 위치와 득점 압박 피처 생성
def add_runner_features(df):
    """루상 상태를 빈 루·득점권·만루와 주자 압박 피처로 변환한다."""
    result = df.copy()
    result["is_empty_base"] = (result["num_runners_on"] == 0).astype("int8")
    result["is_risp"] = (
        (result["runner_on_2b"] == 1) | (result["runner_on_3b"] == 1)
    ).astype("int8")
    result["is_bases_loaded"] = (
        (result["runner_on_1b"] == 1)
        & (result["runner_on_2b"] == 1)
        & (result["runner_on_3b"] == 1)
    ).astype("int8")
    result["runner_pressure"] = (
        result["num_runners_on"] + result["is_risp"]
    ).astype("int8")
    return result


# V2-C 점수·이닝·레버리지 기반 경기 압박 피처 생성
def add_pressure_features(df):
    """현재 투구 전에 알 수 있는 경기 상황으로 압박 피처를 생성한다."""
    result = df.copy()
    result["abs_score_diff"] = result["score_diff_pitcher_team"].abs()
    result["is_tie_game"] = (result["score_diff_pitcher_team"] == 0).astype("int8")
    result["is_close_game"] = (result["abs_score_diff"] <= 1).astype("int8")
    result["is_late_inning"] = (result["inning"] >= 7).astype("int8")
    result["late_close_pressure"] = (
        result["is_late_inning"] * result["is_close_game"]
    ).astype("int8")
    result["is_high_leverage"] = (result["li"] >= 1.5).astype("int8")
    return result


# V2-D 현재 투구 이전 최근 경기 성공률 추세 피처 생성
def add_recent_features(df):
    """현재 행 이전에 계산된 최근 1·3·5경기 통계의 차이를 생성한다."""
    result = df.copy()
    result["pitcher_success_trend_1v5"] = (
        result["asof_pitcher_prev1_game_success_rate"]
        - result["asof_pitcher_prev5_game_success_rate"]
    )
    result["pitcher_success_trend_3v5"] = (
        result["asof_pitcher_prev3_game_success_rate"]
        - result["asof_pitcher_prev5_game_success_rate"]
    )
    result["pitcher_middle_trend_1v5"] = (
        result["asof_pitcher_prev1_game_middle_rate"]
        - result["asof_pitcher_prev5_game_middle_rate"]
    )
    result["pitcher_middle_trend_3v5"] = (
        result["asof_pitcher_prev3_game_middle_rate"]
        - result["asof_pitcher_prev5_game_middle_rate"]
    )
    return result


# V2-E 경험량·구종 집중도·투타 손잡이 상성 피처 생성
def add_experience_matchup_features(df):
    """표본 신뢰도와 투수·타자의 상성을 설명하는 피처를 생성한다."""
    result = df.copy()
    result["log_pitcher_n"] = np.log1p(result["asof_pitcher_n"])
    result["log_batter_n"] = np.log1p(result["asof_batter_n"])
    result["log_pitchmix_n"] = np.log1p(result["asof_pitcher_pitchmix_n"])
    result["pitchmix_concentration"] = result[
        [
            "asof_pitcher_fastball_rate",
            "asof_pitcher_breaking_rate",
            "asof_pitcher_offspeed_rate",
        ]
    ].max(axis=1)
    result["same_hand_matchup"] = (
        result["pitcher_hand"] == result["batter_hand"]
    ).astype("int8")
    return result


# 지정한 그룹만 순서대로 누적하는 피처 생성
def build_feature_groups(df, feature_groups):
    """순차 선택된 피처 그룹만 적용하면서 원본 행과 ID 순서를 유지한다."""
    feature_groups = tuple(feature_groups)
    validate_feature_group_inputs(df, feature_groups)
    result = df.copy(deep=True)

    feature_builders = {
        "count": add_count_features,
        "runners": add_runner_features,
        "pressure": add_pressure_features,
        "recent": add_recent_features,
        "experience_matchup": add_experience_matchup_features,
    }

    for feature_group in feature_groups:
        result = feature_builders[feature_group](result)

    validate_feature_integrity(df, result)
    return result


# 버전에 따른 원본·누적 파생 피처 생성
def build_features(df, version="raw"):
    """원본 행과 row_id 순서를 유지하면서 버전에 맞는 누적 피처를 생성한다."""
    validate_feature_inputs(df, version)
    return build_feature_groups(df, VERSION_FEATURE_GROUPS[version])
