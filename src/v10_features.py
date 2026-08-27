"""V9 기준 모델 위에서 Optuna로 선택할 행 독립 피처 그룹 생성 함수."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.v9_features import validate_required_columns


# 누적 표본의 신뢰도와 최근 성적의 흔들림을 표현하는 피처 목록
RELIABILITY_FEATURE_COLUMNS = [
    "p_success_se",
    "b_success_se",
    "p_middle_se",
    "p_reverse_se",
    "p_history_confidence",
    "b_history_confidence",
    "p_inseason_confidence",
    "b_inseason_confidence",
    "form_success_spread",
    "form_middle_spread",
    "form_1_vs_5",
    "middle_1_vs_5",
]

# 현재 투구 전 경기 압박과 진행 정도를 표현하는 피처 목록
PRESSURE_FEATURE_COLUMNS = [
    "plate_appearance_depth",
    "count_pressure",
    "runner_out_pressure",
    "score_state",
    "inning_bucket",
    "win_expectancy_uncertainty",
    "li_x_late",
    "li_x_runners",
    "li_x_count",
    "comeback_pressure",
]

# CatBoost가 하나의 범주로 학습할 상황 조합 피처 목록
INTERACTION_FEATURE_COLUMNS = [
    "count_hand_code",
    "count_base_code",
    "inning_count_code",
    "game_type_count_code",
    "hand_base_code",
]

# 새로 추가한 범주형 상호작용 피처 목록
V10_CATEGORICAL_COLUMNS = INTERACTION_FEATURE_COLUMNS.copy()

# 선수의 조건별 과거 성공 성향을 나타내는 누수 방지 피처 목록
CONDITIONAL_HISTORY_FEATURE_COLUMNS = [
    "pitcher_count_history_rate",
    "pitcher_count_history_log_n",
    "pitcher_hand_history_rate",
    "pitcher_hand_history_log_n",
    "pitcher_league_history_rate",
    "pitcher_league_history_log_n",
    "batter_count_history_rate",
    "batter_count_history_log_n",
]

# 조건부 과거 성공률의 그룹 키·시간 순서 정의
CONDITIONAL_HISTORY_SPECS = {
    "pitcher_count": (["pitcher_id", "balls_before", "strikes_before"], "asof_pitcher_n"),
    "pitcher_hand": (["pitcher_id", "batter_hand"], "asof_pitcher_n"),
    "pitcher_league": (["pitcher_id", "game_type"], "asof_pitcher_n"),
    "batter_count": (["batter_id", "balls_before", "strikes_before"], "asof_batter_n"),
}

# V10 행 독립 피처 생성에 필요한 입력 컬럼
V10_REQUIRED_COLUMNS = {
    "balls_before",
    "strikes_before",
    "outs_before",
    "inning",
    "game_type",
    "base_state",
    "hand_match",
    "num_runners_on",
    "score_diff_pitcher_team",
    "we_pitcher",
    "li",
    "asof_pitcher_n",
    "asof_batter_n",
    "asof_pitcher_success_rate",
    "asof_batter_success_rate",
    "asof_pitcher_middle_rate",
    "asof_pitcher_reverse_rate",
    "asof_pitcher_prev1_game_success_rate",
    "asof_pitcher_prev3_game_success_rate",
    "asof_pitcher_prev5_game_success_rate",
    "asof_pitcher_prev1_game_middle_rate",
    "asof_pitcher_prev3_game_middle_rate",
    "asof_pitcher_prev5_game_middle_rate",
    "p_in_n",
    "b_in_n",
}


# 0~1 누적률의 표준오차 계산
def binomial_standard_error(rate, count):
    """누적 성공률과 표본 수로 이항비율의 불확실성을 계산한다."""
    probability = pd.to_numeric(rate, errors="coerce").fillna(0.5).clip(0.0, 1.0)
    observations = pd.to_numeric(count, errors="coerce").fillna(0.0).clip(lower=0.0)
    return np.sqrt(probability * (1.0 - probability) / (observations + 1.0))


# 두 범주 코드를 충돌 없는 단일 정수로 결합
def combine_category_codes(left, right, right_cardinality):
    """두 음이 아닌 범주 코드를 CatBoost용 하나의 정수 범주로 결합한다."""
    if int(right_cardinality) < 1:
        raise ValueError("right_cardinality는 1 이상의 정수여야 합니다.")
    left_code = pd.to_numeric(left, errors="coerce").fillna(-1).astype("int64") + 1
    right_code = pd.to_numeric(right, errors="coerce").fillna(-1).astype("int64") + 1
    return (left_code * (int(right_cardinality) + 1) + right_code).astype("int32")


# V9 입력만으로 계산 가능한 신뢰도·압박·상호작용 피처 생성
def add_v10_row_features(frame, confidence_scale=100.0):
    """다른 행과 정답을 참조하지 않고 V10 후보 피처 그룹을 생성한다."""
    validate_required_columns(frame, V10_REQUIRED_COLUMNS, "V10 행 독립 피처")
    if not np.isfinite(float(confidence_scale)) or float(confidence_scale) <= 0:
        raise ValueError("confidence_scale은 0보다 큰 유한한 숫자여야 합니다.")

    result = frame.copy(deep=True)
    original_index = result.index.copy()
    original_row_ids = result["row_id"].copy() if "row_id" in result else None

    # 통산 누적률의 표본 불확실성과 표본 신뢰도 생성
    pitcher_n = pd.to_numeric(result["asof_pitcher_n"], errors="coerce").fillna(0.0)
    batter_n = pd.to_numeric(result["asof_batter_n"], errors="coerce").fillna(0.0)
    result["p_success_se"] = binomial_standard_error(
        result["asof_pitcher_success_rate"], pitcher_n
    )
    result["b_success_se"] = binomial_standard_error(
        result["asof_batter_success_rate"], batter_n
    )
    result["p_middle_se"] = binomial_standard_error(
        result["asof_pitcher_middle_rate"], pitcher_n
    )
    result["p_reverse_se"] = binomial_standard_error(
        result["asof_pitcher_reverse_rate"], pitcher_n
    )
    scale = float(confidence_scale)
    result["p_history_confidence"] = pitcher_n / (pitcher_n + scale)
    result["b_history_confidence"] = batter_n / (batter_n + scale)
    result["p_inseason_confidence"] = result["p_in_n"] / (result["p_in_n"] + scale)
    result["b_inseason_confidence"] = result["b_in_n"] / (result["b_in_n"] + scale)

    # 최근 1·3·5경기 지표의 방향과 흔들림 생성
    recent_success = result[
        [
            "asof_pitcher_prev1_game_success_rate",
            "asof_pitcher_prev3_game_success_rate",
            "asof_pitcher_prev5_game_success_rate",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    recent_middle = result[
        [
            "asof_pitcher_prev1_game_middle_rate",
            "asof_pitcher_prev3_game_middle_rate",
            "asof_pitcher_prev5_game_middle_rate",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    result["form_success_spread"] = recent_success.max(axis=1) - recent_success.min(axis=1)
    result["form_middle_spread"] = recent_middle.max(axis=1) - recent_middle.min(axis=1)
    result["form_1_vs_5"] = recent_success.iloc[:, 0] - recent_success.iloc[:, 2]
    result["middle_1_vs_5"] = recent_middle.iloc[:, 0] - recent_middle.iloc[:, 2]

    # 현재 카운트·주자·이닝·점수의 압박 정도 생성
    balls = pd.to_numeric(result["balls_before"], errors="coerce").fillna(0)
    strikes = pd.to_numeric(result["strikes_before"], errors="coerce").fillna(0)
    outs = pd.to_numeric(result["outs_before"], errors="coerce").fillna(0)
    inning = pd.to_numeric(result["inning"], errors="coerce").fillna(1)
    runners = pd.to_numeric(result["num_runners_on"], errors="coerce").fillna(0)
    leverage = pd.to_numeric(result["li"], errors="coerce").fillna(0).clip(lower=0)
    score_diff = pd.to_numeric(
        result["score_diff_pitcher_team"], errors="coerce"
    ).fillna(0)
    result["plate_appearance_depth"] = balls + strikes
    result["count_pressure"] = (balls == 3).astype(float) + (strikes == 2).astype(float)
    result["runner_out_pressure"] = runners * (3.0 - outs.clip(0, 2))
    result["score_state"] = np.sign(score_diff).astype("int8")
    result["inning_bucket"] = np.select(
        [inning <= 3, inning <= 6, inning <= 9],
        [0, 1, 2],
        default=3,
    ).astype("int8")
    result["win_expectancy_uncertainty"] = 1.0 - (
        2.0 * (pd.to_numeric(result["we_pitcher"], errors="coerce").fillna(0.5) - 0.5).abs()
    ).clip(0.0, 1.0)
    result["li_x_late"] = leverage * (inning >= 7).astype(float)
    result["li_x_runners"] = leverage * runners
    result["li_x_count"] = leverage * result["count_pressure"]
    result["comeback_pressure"] = leverage * (score_diff < 0).astype(float)

    # 원본 범주 조합을 CatBoost가 직접 분기할 수 있는 정수 범주 생성
    count_state = balls.astype("int32") * 3 + strikes.astype("int32")
    result["count_hand_code"] = combine_category_codes(count_state, result["hand_match"], 4)
    result["count_base_code"] = combine_category_codes(count_state, result["base_state"], 8)
    result["inning_count_code"] = combine_category_codes(result["inning_bucket"], count_state, 12)
    result["game_type_count_code"] = combine_category_codes(result["game_type"], count_state, 12)
    result["hand_base_code"] = combine_category_codes(result["hand_match"], result["base_state"], 8)

    if len(result) != len(frame) or not result.index.equals(original_index):
        raise ValueError("V10 피처 생성 중 행 수 또는 인덱스 순서가 바뀌었습니다.")
    if original_row_ids is not None and not result["row_id"].equals(original_row_ids):
        raise ValueError("V10 피처 생성 중 row_id 순서가 바뀌었습니다.")
    return result


# 학습 행에는 과거만, 검증 행에는 전체 학습 집계만 사용하는 조건부 이력 생성
def add_conditional_history_features(
    train_frame,
    valid_frame,
    smoothing=100.0,
    prior_probability=0.5,
    target_column="control_success",
):
    """선수×상황별 과거 성공률을 시간 순서 누수 없이 학습·검증 행에 추가한다."""
    if not np.isfinite(float(smoothing)) or float(smoothing) <= 0:
        raise ValueError("조건부 이력 smoothing은 0보다 큰 유한한 숫자여야 합니다.")
    if not np.isfinite(float(prior_probability)) or not 0 <= float(prior_probability) <= 1:
        raise ValueError("조건부 이력 prior_probability는 0~1의 유한한 숫자여야 합니다.")
    required = {target_column}
    for group_columns, order_column in CONDITIONAL_HISTORY_SPECS.values():
        required.update(group_columns)
        required.add(order_column)
    validate_required_columns(train_frame, required, "조건부 이력 학습")
    validate_required_columns(valid_frame, required - {target_column}, "조건부 이력 검증")
    target = pd.to_numeric(train_frame[target_column], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("조건부 이력 학습 정답은 결측치 없는 0과 1이어야 합니다.")

    train_result = train_frame.copy(deep=True)
    valid_result = valid_frame.copy(deep=True)
    train_index = train_result.index.copy()
    valid_index = valid_result.index.copy()
    train_row_ids = train_result["row_id"].copy() if "row_id" in train_result else None
    valid_row_ids = valid_result["row_id"].copy() if "row_id" in valid_result else None
    # 학습 전체 정답 평균도 현재·미래 행을 포함하므로 고정 중립 사전확률 사용
    global_rate = float(prior_probability)

    for feature_prefix, (group_columns, order_column) in CONDITIONAL_HISTORY_SPECS.items():
        work = train_frame.loc[:, [*group_columns, order_column, target_column]].copy()
        work["__position"] = np.arange(len(work), dtype="int64")
        work = work.sort_values(
            [*group_columns, order_column, "__position"],
            kind="stable",
        )
        grouped = work.groupby(group_columns, sort=False, dropna=False)[target_column]
        work["__prior_n"] = grouped.cumcount().astype(float)
        work["__prior_success"] = grouped.cumsum().astype(float) - work[target_column]
        work["__rate"] = (
            work["__prior_success"] + float(smoothing) * global_rate
        ) / (work["__prior_n"] + float(smoothing))
        work = work.sort_values("__position", kind="stable")
        train_result[f"{feature_prefix}_history_rate"] = work["__rate"].to_numpy()
        train_result[f"{feature_prefix}_history_log_n"] = np.log1p(
            work["__prior_n"].to_numpy()
        )

        # 검증 행은 학습 구간 전체의 조건별 집계만 조회하는 고정 lookup 적용
        lookup = (
            train_frame.groupby(group_columns, dropna=False)[target_column]
            .agg(__history_n="size", __history_success="sum")
            .reset_index()
        )
        lookup["__history_rate"] = (
            lookup["__history_success"] + float(smoothing) * global_rate
        ) / (lookup["__history_n"] + float(smoothing))
        valid_keys = valid_frame.loc[:, group_columns].copy()
        valid_keys["__position"] = np.arange(len(valid_keys), dtype="int64")
        mapped = valid_keys.merge(
            lookup.loc[:, [*group_columns, "__history_n", "__history_rate"]],
            on=group_columns,
            how="left",
            sort=False,
            validate="many_to_one",
        ).sort_values("__position", kind="stable")
        valid_result[f"{feature_prefix}_history_rate"] = (
            mapped["__history_rate"].fillna(global_rate).to_numpy()
        )
        valid_result[f"{feature_prefix}_history_log_n"] = np.log1p(
            mapped["__history_n"].fillna(0.0).to_numpy()
        )

    if not train_result.index.equals(train_index) or not valid_result.index.equals(valid_index):
        raise ValueError("조건부 이력 피처 생성 중 인덱스 순서가 바뀌었습니다.")
    if train_row_ids is not None and not train_result["row_id"].equals(train_row_ids):
        raise ValueError("조건부 이력 학습 row_id 순서가 바뀌었습니다.")
    if valid_row_ids is not None and not valid_result["row_id"].equals(valid_row_ids):
        raise ValueError("조건부 이력 검증 row_id 순서가 바뀌었습니다.")
    return train_result, valid_result
