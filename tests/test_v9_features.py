"""공개 988점 v9 피처의 값·누수·행 정합성 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.v9_features import (
    CAREER_PROFILE_FEATURE_COLUMNS,
    INSEASON_SPECS,
    V9_CATEGORICAL_COLUMNS,
    add_inseason_features,
    add_career_profile_features,
    add_v9_context_features,
    build_end_of_history_priors,
    build_career_cumulative_tables,
    build_next_season_career_lookups,
    build_season_start_priors,
    calculate_inseason_global_priors,
)


# v9 피처 테스트용 두 시즌 누적 데이터 생성
def make_v9_frame():
    """상황 피처와 시즌 내 누적 계산에 필요한 최소 입력을 반환한다."""
    return pd.DataFrame(
        {
            "row_id": ["a", "b", "c", "d"],
            "season": [2023, 2023, 2024, 2024],
            "top_bottom": ["T", "B", "T", "B"],
            "game_type": ["R", "R", "R", "F"],
            "base_state": ["___", "1__", "_2_", "123"],
            "balls_before": [3, 1, 0, 2],
            "strikes_before": [2, 2, 1, 0],
            "pitcher_hand": [1, 1, 1, 1],
            "batter_hand": [0, 1, 0, 1],
            "pitcher_id": [10, 10, 10, 10],
            "batter_id": [20, 20, 20, 20],
            "pitcher_team_id": [30, 30, 30, 30],
            "batter_team_id": [40, 40, 40, 40],
            "runner_on_2b": [0, 1, 0, 1],
            "runner_on_3b": [0, 0, 1, 1],
            "inning": [8, 4, 7, 9],
            "score_diff_pitcher_team": [-1, 4, 2, 0],
            "home_win_expectancy": [0.6, 0.4, 0.7, 0.5],
            "away_win_expectancy": [0.4, 0.6, 0.3, 0.5],
            "li": [2.0, 0.5, 1.5, 3.0],
            "asof_pitcher_n": [100, 110, 110, 120],
            "asof_pitcher_success_rate": [0.50, 0.50, 0.50, 65 / 120],
            "asof_pitcher_middle_rate": [0.20, 0.20, 0.20, 0.20],
            "asof_pitcher_reverse_rate": [0.10, 0.10, 0.10, 0.10],
            "asof_pitcher_prev1_game_success_rate": [0.6, 0.4, 0.7, 0.5],
            "asof_pitcher_prev3_game_success_rate": [0.55, 0.45, 0.6, 0.5],
            "asof_pitcher_prev5_game_success_rate": [0.50, 0.50, 0.5, 0.5],
            "asof_pitcher_prev1_game_middle_rate": [0.3, 0.2, 0.25, 0.2],
            "asof_pitcher_prev3_game_middle_rate": [0.25, 0.2, 0.2, 0.2],
            "asof_batter_n": [80, 90, 90, 100],
            "asof_batter_success_rate": [0.50, 0.50, 0.50, 0.55],
            "asof_batter_middle_rate": [0.10, 0.10, 0.10, 0.10],
        }
    )


# v9 상황 피처 값과 원본 행 순서 유지 확인
def test_v9_context_features_and_integrity():
    source = make_v9_frame()
    featured = add_v9_context_features(source)
    assert featured["row_id"].tolist() == source["row_id"].tolist()
    assert featured["count_state"].tolist() == [11, 5, 1, 6]
    assert featured["full_count"].tolist() == [1, 0, 0, 0]
    assert featured["scoring_pos"].tolist() == [0, 1, 1, 1]
    assert featured["late_close"].tolist() == [1, 0, 1, 1]
    assert all(pd.api.types.is_integer_dtype(featured[column]) for column in V9_CATEGORICAL_COLUMNS)


# 시즌 시작 prior와 학습 종료 prior의 미래 시즌 제외 확인
def test_v9_prior_tables_use_requested_history_only():
    source = make_v9_frame()
    season_priors = build_season_start_priors(source, "p")
    prior_2024 = season_priors.query("season == 2024 and pitcher_id == 10").iloc[0]
    assert prior_2024["prior_n"] == 110

    history_priors = build_end_of_history_priors(source.query("season < 2024"), "p")
    assert history_priors.loc[0, "prior_n"] == 111
    source.loc[source["season"] == 2024, "asof_pitcher_n"] = 9999
    unchanged = build_end_of_history_priors(source.query("season < 2024"), "p")
    pd.testing.assert_frame_equal(history_priors, unchanged)


# 시즌 내 누적률 계산과 입력 행 재배열 독립성 확인
def test_v9_inseason_features_are_row_independent():
    source = make_v9_frame()
    train_history = source.query("season < 2024")
    valid = source.query("season == 2024").copy()
    priors = {
        prefix: build_end_of_history_priors(train_history, prefix)
        for prefix in INSEASON_SPECS
    }
    global_priors = calculate_inseason_global_priors(train_history)
    first = add_inseason_features(valid, priors, global_priors, smoothing=10)
    shuffled = add_inseason_features(
        valid.iloc[::-1],
        priors,
        global_priors,
        smoothing=10,
    ).sort_values("row_id")
    first = first.sort_values("row_id")
    columns = [column for column in first if "_in_" in column or column.endswith("_in_n")]
    pd.testing.assert_frame_equal(
        first[["row_id", *columns]].reset_index(drop=True),
        shuffled[["row_id", *columns]].reset_index(drop=True),
    )
    assert first.loc[first["row_id"] == "c", "p_in_n"].iloc[0] == 0
    assert first.loc[first["row_id"] == "d", "p_in_n"].iloc[0] == 9


# 잘못된 prior 구성과 smoothing 값 거부 확인
def test_v9_inseason_validation_errors():
    source = make_v9_frame().query("season == 2024")
    priors = {
        prefix: build_end_of_history_priors(make_v9_frame().query("season < 2024"), prefix)
        for prefix in INSEASON_SPECS
    }
    global_priors = calculate_inseason_global_priors(make_v9_frame())
    with pytest.raises(ValueError, match="smoothing"):
        add_inseason_features(source, priors, global_priors, smoothing=0)
    with pytest.raises(ValueError, match="투수와 타자"):
        add_inseason_features(source, {"p": priors["p"]}, global_priors)


# B+ 커리어 프로파일 25개와 다음 시즌 lookup 생성 확인
def test_v9_career_profile_and_next_season_lookup():
    source = make_v9_frame()
    global_priors = calculate_inseason_global_priors(source)
    season_priors = {
        prefix: build_season_start_priors(source, prefix)
        for prefix in INSEASON_SPECS
    }
    inseason = add_inseason_features(
        source,
        season_priors,
        global_priors,
        join_on_season=True,
    )
    cumulative = build_career_cumulative_tables(source, target_season=2025)
    featured = add_career_profile_features(inseason, cumulative, global_priors)
    assert featured["row_id"].tolist() == source["row_id"].tolist()
    assert set(CAREER_PROFILE_FEATURE_COLUMNS).issubset(featured.columns)
    assert len(CAREER_PROFILE_FEATURE_COLUMNS) == 25

    lookups = build_next_season_career_lookups(
        cumulative,
        target_season=2025,
        global_priors=global_priors,
    )
    assert lookups["p"]["pitcher_id"].tolist() == [10]
    assert "p_lag1_success" in lookups["p"]
    assert "b_lag1_success" in lookups["b"]
