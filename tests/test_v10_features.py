"""V10 Optuna 후보 피처의 값·안전성·행 독립성 검사."""

import numpy as np
import optuna
import pandas as pd
import pytest

from src.v10_features import (
    CONDITIONAL_HISTORY_FEATURE_COLUMNS,
    INTERACTION_FEATURE_COLUMNS,
    PRESSURE_FEATURE_COLUMNS,
    RELIABILITY_FEATURE_COLUMNS,
    add_v10_row_features,
    add_conditional_history_features,
    binomial_standard_error,
)
from scripts.issue19_optuna_features import (
    DECISION_FOLDS,
    FEATURE_GROUPS,
    enqueue_feature_anchor_trials,
    enqueue_v9_baseline_trial,
    make_fold_scoring_mask,
    make_fold_masks,
    make_stability_objective_score,
    select_feature_columns,
)


# V10 피처 테스트용 최소 입력 생성
def make_v10_frame():
    """V9 파생 피처가 존재하는 두 행짜리 테스트 입력을 반환한다."""
    return pd.DataFrame(
        {
            "row_id": ["ROW_2", "ROW_1"],
            "balls_before": [3, 0],
            "strikes_before": [2, 1],
            "outs_before": [0, 2],
            "inning": [8, 2],
            "game_type": [0, 1],
            "base_state": [7, 0],
            "hand_match": [3, 0],
            "num_runners_on": [3, 0],
            "score_diff_pitcher_team": [-1, 4],
            "we_pitcher": [0.48, 0.80],
            "li": [2.0, 0.5],
            "asof_pitcher_n": [99, 0],
            "asof_batter_n": [399, 0],
            "asof_pitcher_success_rate": [0.60, np.nan],
            "asof_batter_success_rate": [0.40, np.nan],
            "asof_pitcher_middle_rate": [0.50, np.nan],
            "asof_pitcher_reverse_rate": [0.20, np.nan],
            "asof_pitcher_prev1_game_success_rate": [0.70, np.nan],
            "asof_pitcher_prev3_game_success_rate": [0.60, np.nan],
            "asof_pitcher_prev5_game_success_rate": [0.50, np.nan],
            "asof_pitcher_prev1_game_middle_rate": [0.55, np.nan],
            "asof_pitcher_prev3_game_middle_rate": [0.50, np.nan],
            "asof_pitcher_prev5_game_middle_rate": [0.45, np.nan],
            "p_in_n": [50.0, 0.0],
            "b_in_n": [100.0, 0.0],
        }
    )


# 이항비율 표준오차 계산 확인
def test_binomial_standard_error():
    result = binomial_standard_error(pd.Series([0.5]), pd.Series([99]))
    assert result.iloc[0] == pytest.approx(0.05)


# 모든 V10 그룹과 대표 값 생성 확인
def test_add_v10_row_features_creates_expected_groups():
    source = make_v10_frame()
    result = add_v10_row_features(source, confidence_scale=100.0)

    expected = {
        *RELIABILITY_FEATURE_COLUMNS,
        *PRESSURE_FEATURE_COLUMNS,
        *INTERACTION_FEATURE_COLUMNS,
    }
    assert expected.issubset(result.columns)
    assert result.loc[0, "p_history_confidence"] == pytest.approx(99 / 199)
    assert result.loc[0, "form_1_vs_5"] == pytest.approx(0.20)
    assert result.loc[0, "plate_appearance_depth"] == 5
    assert result.loc[0, "count_pressure"] == 2
    assert result.loc[0, "runner_out_pressure"] == 9
    assert result.loc[0, "li_x_count"] == pytest.approx(4.0)


# 입력 불변과 row_id 순서 유지 확인
def test_add_v10_row_features_preserves_source_and_order():
    source = make_v10_frame()
    original = source.copy(deep=True)
    result = add_v10_row_features(source)

    pd.testing.assert_frame_equal(source, original)
    assert result["row_id"].tolist() == ["ROW_2", "ROW_1"]
    assert result.index.equals(source.index)


# 행 순서를 바꿔도 같은 행의 피처가 동일한지 확인
def test_v10_features_are_row_independent():
    source = make_v10_frame()
    forward = add_v10_row_features(source).set_index("row_id").sort_index()
    reversed_result = (
        add_v10_row_features(source.iloc[::-1].reset_index(drop=True))
        .set_index("row_id")
        .sort_index()
    )
    columns = [
        *RELIABILITY_FEATURE_COLUMNS,
        *PRESSURE_FEATURE_COLUMNS,
        *INTERACTION_FEATURE_COLUMNS,
    ]
    pd.testing.assert_frame_equal(forward[columns], reversed_result[columns])


# 잘못된 신뢰도 설정의 조기 거부 확인
def test_v10_features_reject_invalid_confidence_scale():
    with pytest.raises(ValueError, match="confidence_scale"):
        add_v10_row_features(make_v10_frame(), confidence_scale=0)


# 2022 체제 단절 Fold의 의사결정 제외 확인
def test_issue19_decision_folds_exclude_2022():
    frame = pd.DataFrame(
        {
            "season": [2021, 2022, 2023, 2024, 2024],
            "game_month": [5, 5, 5, 7, 9],
        }
    )
    folds = make_fold_masks(frame, include_reference=True)

    assert "2022_full" not in DECISION_FOLDS
    assert "2022_full" in folds
    assert folds["2024_09_10"][1].tolist() == [False, False, False, False, True]


# V9와 같은 점수의 목적함수 기준값 확인
def test_stability_objective_is_zero_for_v9_without_new_features():
    baseline = {
        "2023_full": 0.248,
        "2024_full": 0.249,
        "2024_09_10": 0.250,
    }
    score = make_stability_objective_score(baseline, baseline, added_feature_count=0)
    assert score == pytest.approx(0.0)


# 한 Fold가 나빠지는 후보의 최악 Fold 패널티 확인
def test_stability_objective_penalizes_unstable_candidate():
    baseline = {
        "2023_full": 0.248,
        "2024_full": 0.249,
        "2024_09_10": 0.250,
    }
    unstable = {
        "2023_full": 0.2479,
        "2024_full": 0.2489,
        "2024_09_10": 0.2504,
    }
    assert make_stability_objective_score(unstable, baseline, 5) > 0


# 활성화된 피처 그룹만 V9 뒤에 추가되는지 확인
def test_select_feature_columns_uses_only_enabled_groups():
    columns = select_feature_columns(
        ["base_a", "base_b"],
        {"reliability": True, "pressure": False},
    )
    assert columns[:2] == ["base_a", "base_b"]
    assert set(RELIABILITY_FEATURE_COLUMNS).issubset(columns)
    assert not set(PRESSURE_FEATURE_COLUMNS).intersection(columns)


# Optuna 첫 trial의 V9 기준 설정 예약 확인
def test_enqueue_v9_baseline_trial_only_once():
    study = optuna.create_study(direction="minimize")
    assert enqueue_v9_baseline_trial(study, "smoke") is True
    assert enqueue_v9_baseline_trial(study, "smoke") is False
    assert study.trials[0].state.name == "WAITING"
    assert study.trials[0].system_attrs["fixed_params"]["use_reliability"] is False


# 각 피처 그룹 단독 anchor trial 예약 확인
def test_enqueue_feature_anchor_trials_after_baseline():
    study = optuna.create_study(direction="minimize")
    enqueue_v9_baseline_trial(study, "pilot")
    assert enqueue_feature_anchor_trials(study, "pilot") == len(FEATURE_GROUPS)
    assert len(study.trials) == 1 + len(FEATURE_GROUPS)
    fixed = study.trials[1].system_attrs["fixed_params"]
    enabled = [name for name in FEATURE_GROUPS if fixed[f"use_{name}"]]
    assert enabled == [next(iter(FEATURE_GROUPS))]


# 조건부 이력의 현재 정답 제외와 검증 고정 lookup 확인
def test_conditional_history_uses_only_previous_training_targets():
    train = pd.DataFrame(
        {
            "row_id": ["A", "B", "C"],
            "pitcher_id": [1, 1, 1],
            "batter_id": [10, 10, 10],
            "balls_before": [0, 0, 1],
            "strikes_before": [0, 0, 0],
            "batter_hand": [1, 1, 1],
            "game_type": ["R", "R", "R"],
            "asof_pitcher_n": [0, 1, 2],
            "asof_batter_n": [0, 1, 2],
            "control_success": [1, 0, 1],
        }
    )
    valid = train.drop(columns="control_success").iloc[[0]].copy()
    valid["row_id"] = "V"
    valid["asof_pitcher_n"] = 3
    valid["asof_batter_n"] = 3

    encoded_train, encoded_valid = add_conditional_history_features(
        train,
        valid,
        smoothing=2.0,
        prior_probability=0.5,
    )

    assert set(CONDITIONAL_HISTORY_FEATURE_COLUMNS).issubset(encoded_train.columns)
    assert encoded_train.loc[0, "pitcher_count_history_rate"] == pytest.approx(0.5)
    assert encoded_train.loc[1, "pitcher_count_history_rate"] == pytest.approx(2 / 3)
    assert encoded_valid.loc[0, "pitcher_count_history_rate"] == pytest.approx(0.5)
    assert encoded_train["row_id"].tolist() == ["A", "B", "C"]
    assert encoded_valid["row_id"].tolist() == ["V"]


# 2023 체제 단절 Fold의 R리그 전용 채점 확인
def test_2023_fold_scores_only_regular_league():
    valid = pd.DataFrame({"game_type": [0, 1, 0, 1]})
    assert make_fold_scoring_mask("2023_full", valid).tolist() == [True, False, True, False]
    assert make_fold_scoring_mask("2024_full", valid).tolist() == [True, True, True, True]
