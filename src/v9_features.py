"""공개 988점 v9의 행 독립 피처와 시즌 내 누적 기록 생성 함수."""

from __future__ import annotations

import numpy as np
import pandas as pd


# 원본 문자열 범주의 재현 가능한 정수 매핑
STRING_CATEGORY_MAPS = {
    "top_bottom": {"T": 0, "B": 1},
    "game_type": {"R": 0, "F": 1},
    "base_state": {
        "___": 0,
        "1__": 1,
        "_2_": 2,
        "__3": 3,
        "12_": 4,
        "1_3": 5,
        "_23": 6,
        "123": 7,
    },
}

# CatBoost가 범주형으로 처리할 원본 식별·상황 컬럼
V9_CATEGORICAL_COLUMNS = [
    "top_bottom",
    "game_type",
    "base_state",
    "pitcher_hand",
    "batter_hand",
    "pitcher_id",
    "batter_id",
    "pitcher_team_id",
    "batter_team_id",
]

# 시즌 내 기록 복원에 사용할 투수·타자 누적 통계 정의
INSEASON_SPECS = {
    "p": {
        "id_column": "pitcher_id",
        "count_column": "asof_pitcher_n",
        "rate_columns": [
            "asof_pitcher_success_rate",
            "asof_pitcher_middle_rate",
            "asof_pitcher_reverse_rate",
        ],
    },
    "b": {
        "id_column": "batter_id",
        "count_column": "asof_batter_n",
        "rate_columns": [
            "asof_batter_success_rate",
            "asof_batter_middle_rate",
        ],
    },
}

# 검증에서 세 시즌 모두 개선된 B+ 커리어 프로파일 피처 순서
CAREER_PROFILE_FEATURE_COLUMNS = [
    "p_lag1_success",
    "p_lag1_middle",
    "p_lag1_reverse",
    "p_lag2_success",
    "p_lag3p_success",
    "p_lag1_n",
    "p_log_lag1_n",
    "p_log_lag2_n",
    "p_log_lag3p_n",
    "p_trend",
    "p_lag1_vs_old",
    "p_vol",
    "p_in_vs_lag1",
    "b_lag1_success",
    "b_lag1_middle",
    "b_lag2_success",
    "b_lag3p_success",
    "b_lag1_n",
    "b_log_lag1_n",
    "b_log_lag2_n",
    "b_log_lag3p_n",
    "b_trend",
    "b_lag1_vs_old",
    "b_vol",
    "b_in_vs_lag1",
]

# v9 기본 파생 피처 생성에 필요한 원본 컬럼
V9_CONTEXT_REQUIRED_COLUMNS = {
    "top_bottom",
    "game_type",
    "base_state",
    "balls_before",
    "strikes_before",
    "pitcher_hand",
    "batter_hand",
    "runner_on_2b",
    "runner_on_3b",
    "inning",
    "score_diff_pitcher_team",
    "home_win_expectancy",
    "away_win_expectancy",
    "li",
    "asof_pitcher_prev1_game_success_rate",
    "asof_pitcher_prev3_game_success_rate",
    "asof_pitcher_prev5_game_success_rate",
    "asof_pitcher_prev1_game_middle_rate",
    "asof_pitcher_prev3_game_middle_rate",
    "asof_pitcher_success_rate",
    "asof_batter_success_rate",
    "asof_pitcher_n",
    "asof_batter_n",
    *V9_CATEGORICAL_COLUMNS,
}


# 필수 컬럼 누락의 조기 검사
def validate_required_columns(frame, required_columns, context):
    """작업에 필요한 컬럼이 모두 존재하는지 검사한다."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{context} 입력은 비어 있지 않은 DataFrame이어야 합니다.")
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{context} 필수 컬럼이 없습니다: {missing}")


# 문자열 범주와 야구 상황·최근 흐름 파생 피처 생성
def add_v9_context_features(frame):
    """원본 행 순서를 유지하면서 v9의 행 독립 파생 피처를 생성한다."""
    validate_required_columns(frame, V9_CONTEXT_REQUIRED_COLUMNS, "v9 상황 피처")
    result = frame.copy(deep=True)
    original_index = result.index.copy()
    original_row_ids = result["row_id"].copy() if "row_id" in result else None
    top_bottom_raw = result["top_bottom"].astype("string")

    # 고정된 문자열 범주 정수 변환
    for column, mapping in STRING_CATEGORY_MAPS.items():
        result[column] = (
            result[column]
            .astype("string")
            .map(mapping)
            .fillna(-1)
            .astype("int32")
        )

    # 투구 전 볼·스트라이크 카운트 상황 생성
    balls = result["balls_before"]
    strikes = result["strikes_before"]
    result["count_state"] = balls * 3 + strikes
    result["count_diff"] = balls - strikes
    result["ahead"] = (strikes > balls).astype("int8")
    result["full_count"] = ((balls == 3) & (strikes == 2)).astype("int8")
    result["two_strike"] = (strikes == 2).astype("int8")
    result["three_ball"] = (balls == 3).astype("int8")

    # 투타 손잡이·주자·경기 압박 상황 생성
    result["hand_match"] = (
        pd.to_numeric(result["pitcher_hand"], errors="coerce").fillna(-1).astype(int) * 2
        + pd.to_numeric(result["batter_hand"], errors="coerce").fillna(-1).astype(int)
    )
    result["scoring_pos"] = (
        (result["runner_on_2b"] == 1) | (result["runner_on_3b"] == 1)
    ).astype("int8")
    result["late_close"] = (
        (result["inning"] >= 7)
        & (result["score_diff_pitcher_team"].abs() <= 2)
    ).astype("int8")
    result["abs_score_diff"] = result["score_diff_pitcher_team"].abs()
    result["we_pitcher"] = np.where(
        top_bottom_raw.to_numpy() == "T",
        result["home_win_expectancy"],
        result["away_win_expectancy"],
    )
    result["log_li"] = np.log1p(result["li"].clip(lower=0))

    # 최근 경기와 전체 누적 성적의 차이 생성
    result["form_1_vs_all"] = (
        result["asof_pitcher_prev1_game_success_rate"]
        - result["asof_pitcher_success_rate"]
    )
    result["form_3_vs_all"] = (
        result["asof_pitcher_prev3_game_success_rate"]
        - result["asof_pitcher_success_rate"]
    )
    result["form_5_vs_all"] = (
        result["asof_pitcher_prev5_game_success_rate"]
        - result["asof_pitcher_success_rate"]
    )
    result["mid_1_vs_all"] = (
        result["asof_pitcher_prev1_game_middle_rate"]
        - result["asof_pitcher_middle_rate"]
    )
    result["mid_3_vs_all"] = (
        result["asof_pitcher_prev3_game_middle_rate"]
        - result["asof_pitcher_middle_rate"]
    )
    result["pb_gap"] = (
        result["asof_pitcher_success_rate"] - result["asof_batter_success_rate"]
    )
    result["log_pn"] = np.log1p(result["asof_pitcher_n"].clip(lower=0))
    result["log_bn"] = np.log1p(result["asof_batter_n"].clip(lower=0))
    result["p_new"] = (result["asof_pitcher_n"] < 100).astype("int8")
    result["b_new"] = (result["asof_batter_n"] < 100).astype("int8")

    # CatBoost 범주형 컬럼의 정수 자료형 통일
    for column in V9_CATEGORICAL_COLUMNS:
        result[column] = (
            pd.to_numeric(result[column], errors="coerce").fillna(-1).astype("int32")
        )

    if not result.index.equals(original_index):
        raise ValueError("v9 상황 피처 생성 중 인덱스 순서가 바뀌었습니다.")
    if original_row_ids is not None and not result["row_id"].equals(original_row_ids):
        raise ValueError("v9 상황 피처 생성 중 row_id 순서가 바뀌었습니다.")
    return result


# 학습 구간 전역 사전확률 계산
def calculate_inseason_global_priors(frame):
    """학습 구간의 asof 누적률에서 시즌 내 평활화용 전역 사전확률을 계산한다."""
    required = {
        rate_column
        for spec in INSEASON_SPECS.values()
        for rate_column in spec["rate_columns"]
    }
    validate_required_columns(frame, required, "시즌 내 전역 사전확률")
    priors = {}
    for column in sorted(required):
        values = pd.to_numeric(frame[column], errors="coerce")
        if not values.notna().any():
            raise ValueError(f"전역 사전확률을 계산할 값이 없습니다: {column}")
        priors[column] = float(values.mean())
    return priors


# 각 선수·시즌 시작 시점 prior 표 생성
def build_season_start_priors(frame, prefix):
    """각 선수·시즌의 첫 행에 저장된 투구 전 누적 기록을 prior로 반환한다."""
    if prefix not in INSEASON_SPECS:
        raise ValueError(f"지원하지 않는 시즌 내 prefix입니다: {prefix}")
    spec = INSEASON_SPECS[prefix]
    required = {"season", spec["id_column"], spec["count_column"], *spec["rate_columns"]}
    validate_required_columns(frame, required, "시즌 시작 prior")
    ordered = frame.sort_values(
        ["season", spec["id_column"], spec["count_column"]],
        kind="stable",
    )
    columns = ["season", spec["id_column"], spec["count_column"], *spec["rate_columns"]]
    priors = ordered.loc[:, columns].drop_duplicates(
        ["season", spec["id_column"]],
        keep="first",
    )
    return priors.rename(columns={spec["count_column"]: "prior_n"}).reset_index(drop=True)


# 학습 종료 시점 선수별 prior 표 생성
def build_end_of_history_priors(frame, prefix):
    """선수별 마지막 학습 행까지 포함한 누적 상태를 다음 시즌 prior로 반환한다."""
    if prefix not in INSEASON_SPECS:
        raise ValueError(f"지원하지 않는 시즌 내 prefix입니다: {prefix}")
    spec = INSEASON_SPECS[prefix]
    required = {spec["id_column"], spec["count_column"], *spec["rate_columns"]}
    validate_required_columns(frame, required, "학습 종료 prior")
    ordered = frame.sort_values(
        [spec["id_column"], spec["count_column"]],
        kind="stable",
    )
    columns = [spec["id_column"], spec["count_column"], *spec["rate_columns"]]
    priors = ordered.loc[:, columns].drop_duplicates(spec["id_column"], keep="last").copy()
    priors["prior_n"] = priors[spec["count_column"]] + 1
    return priors.drop(columns=[spec["count_column"]]).reset_index(drop=True)


# 선수 prior와 현재 asof 누적의 차이를 사용한 시즌 내 피처 생성
def add_inseason_features(
    frame,
    priors_by_prefix,
    global_priors,
    smoothing=50.0,
    join_on_season=False,
):
    """고정 prior와 현재 행의 asof 값만 사용해 시즌 내 누적률을 복원한다."""
    if not np.isfinite(float(smoothing)) or float(smoothing) <= 0:
        raise ValueError("시즌 내 smoothing은 0보다 큰 유한한 숫자여야 합니다.")
    if set(priors_by_prefix) != set(INSEASON_SPECS):
        raise ValueError("투수와 타자 prior 표가 모두 필요합니다.")
    result = frame.copy(deep=True)
    original_index = result.index.copy()
    original_row_ids = result["row_id"].copy() if "row_id" in result else None

    for prefix, spec in INSEASON_SPECS.items():
        id_column = spec["id_column"]
        count_column = spec["count_column"]
        rate_columns = spec["rate_columns"]
        required = {id_column, count_column, *rate_columns}
        if join_on_season:
            required.add("season")
        validate_required_columns(result, required, f"{prefix} 시즌 내 피처")

        prior_table = priors_by_prefix[prefix].copy()
        join_columns = [id_column]
        if join_on_season:
            join_columns.insert(0, "season")
        expected_prior_columns = {*join_columns, "prior_n", *rate_columns}
        missing = sorted(expected_prior_columns - set(prior_table.columns))
        if missing:
            raise ValueError(f"{prefix} prior 컬럼이 부족합니다: {missing}")
        if prior_table.duplicated(join_columns).any():
            raise ValueError(f"{prefix} prior 키가 중복되었습니다.")

        renamed_rates = {column: f"__prior_{prefix}_{column}" for column in rate_columns}
        prior_table = prior_table.rename(columns=renamed_rates)
        prior_count_column = f"__prior_{prefix}_n"
        prior_table = prior_table.rename(columns={"prior_n": prior_count_column})
        result = result.merge(
            prior_table.loc[:, [*join_columns, prior_count_column, *renamed_rates.values()]],
            on=join_columns,
            how="left",
            sort=False,
            validate="many_to_one",
        )
        result.index = original_index

        current_n = pd.to_numeric(result[count_column], errors="coerce").fillna(0).to_numpy(float)
        prior_n = pd.to_numeric(result[prior_count_column], errors="coerce").fillna(0).to_numpy(float)
        prior_n = np.minimum(np.maximum(prior_n, 0.0), current_n)
        in_n = np.maximum(current_n - prior_n, 0.0)

        for rate_column in rate_columns:
            if rate_column not in global_priors:
                raise ValueError(f"전역 사전확률이 없습니다: {rate_column}")
            global_probability = float(global_priors[rate_column])
            if not 0 <= global_probability <= 1:
                raise ValueError(f"전역 사전확률이 0~1 범위를 벗어났습니다: {rate_column}")
            current_rate = pd.to_numeric(result[rate_column], errors="coerce").to_numpy(float)
            prior_rate = pd.to_numeric(
                result[renamed_rates[rate_column]], errors="coerce"
            ).to_numpy(float)
            current_success = np.where(
                current_n > 0,
                current_n * np.nan_to_num(current_rate, nan=global_probability),
                0.0,
            )
            prior_success = prior_n * np.nan_to_num(prior_rate, nan=global_probability)
            in_success = np.clip(current_success - prior_success, 0.0, in_n)
            short_name = (
                rate_column
                .replace("asof_pitcher_", "")
                .replace("asof_batter_", "")
                .replace("_rate", "")
            )
            result[f"{prefix}_in_{short_name}"] = (
                in_success + float(smoothing) * global_probability
            ) / (in_n + float(smoothing))
            result[f"{prefix}_prior_{short_name}"] = (
                prior_success + float(smoothing) * global_probability
            ) / (prior_n + float(smoothing))
            result[f"{prefix}_in_{short_name}_vs_asof"] = (
                result[f"{prefix}_in_{short_name}"]
                - np.nan_to_num(current_rate, nan=global_probability)
            )

        result[f"{prefix}_in_n"] = in_n
        result[f"{prefix}_log_in_n"] = np.log1p(in_n)
        result[f"{prefix}_log_prior_n"] = np.log1p(prior_n)
        result[f"{prefix}_in_share"] = in_n / np.maximum(current_n, 1.0)
        result = result.drop(
            columns=[prior_count_column, *renamed_rates.values()],
        )

    if len(result) != len(frame) or not result.index.equals(original_index):
        raise ValueError("시즌 내 피처 생성 중 행 수 또는 인덱스 순서가 바뀌었습니다.")
    if original_row_ids is not None and not result["row_id"].equals(original_row_ids):
        raise ValueError("시즌 내 피처 생성 중 row_id 순서가 바뀌었습니다.")
    return result


# 한 누적률 컬럼의 짧은 피처 이름 생성
def short_rate_name(rate_column):
    """asof 투수·타자 누적률 컬럼을 success·middle·reverse 이름으로 줄인다."""
    return (
        rate_column
        .replace("asof_pitcher_", "")
        .replace("asof_batter_", "")
        .replace("_rate", "")
    )


# 선수·시즌별 시작 누적 상태의 연속 격자 생성
def build_career_cumulative_grid(frame, prefix, target_season):
    """선수별 시즌 시작 상태와 다음 시즌 시작 상태를 연속 시즌 격자로 만든다."""
    if prefix not in INSEASON_SPECS:
        raise ValueError(f"지원하지 않는 커리어 prefix입니다: {prefix}")
    spec = INSEASON_SPECS[prefix]
    id_column = spec["id_column"]
    rate_columns = spec["rate_columns"]
    season_start = build_season_start_priors(frame, prefix)
    if int(target_season) in set(season_start["season"].unique()):
        all_states = season_start
    else:
        final_state = build_end_of_history_priors(frame, prefix)
        final_state["season"] = int(target_season)
        all_states = pd.concat([season_start, final_state], ignore_index=True)
    minimum_season = int(frame["season"].min()) - 2
    seasons = list(range(minimum_season, int(target_season) + 1))
    grid = pd.MultiIndex.from_product(
        [np.sort(frame[id_column].unique()), seasons],
        names=[id_column, "season"],
    )
    columns = [id_column, "season", "prior_n", *rate_columns]
    cumulative = (
        all_states.loc[:, columns]
        .set_index([id_column, "season"])
        .reindex(grid)
        .sort_index()
    )
    cumulative = cumulative.groupby(level=0).bfill()
    cumulative["prior_n"] = cumulative["prior_n"].fillna(0.0)
    return cumulative


# 투수·타자 커리어 누적 격자 묶음 생성
def build_career_cumulative_tables(frame, target_season):
    """투수와 타자의 lag 커리어 프로파일 계산용 누적 격자를 반환한다."""
    return {
        prefix: build_career_cumulative_grid(frame, prefix, target_season)
        for prefix in INSEASON_SPECS
    }


# 누적 상태 두 시점 사이의 표본 수와 평활화 성적 계산
def slice_career_interval(cumulative, high_keys, low_keys, rate_columns, global_priors, smoothing):
    """두 시즌 시작 누적 상태의 차이로 한 시즌 구간 성적을 계산한다."""
    high = cumulative.reindex(high_keys)
    low = cumulative.reindex(low_keys)
    high_n = np.nan_to_num(high["prior_n"].to_numpy(float), nan=0.0)
    low_n = np.nan_to_num(low["prior_n"].to_numpy(float), nan=0.0)
    interval_n = np.maximum(high_n - low_n, 0.0)
    interval_rates = {}
    for rate_column in rate_columns:
        global_probability = float(global_priors[rate_column])
        high_success = high_n * np.nan_to_num(
            high[rate_column].to_numpy(float),
            nan=global_probability,
        )
        low_success = low_n * np.nan_to_num(
            low[rate_column].to_numpy(float),
            nan=global_probability,
        )
        interval_success = np.clip(high_success - low_success, 0.0, interval_n)
        interval_rates[rate_column] = (
            interval_success + smoothing * global_probability
        ) / (interval_n + smoothing)
    return interval_n, interval_rates


# 직전·전전·과거 시즌 성적 기반 B+ 커리어 프로파일 생성
def add_career_profile_features(
    frame,
    cumulative_tables,
    global_priors,
    smoothing=50.0,
):
    """train-only 시즌 시작 누적표로 lag·추세·변동성 커리어 피처를 생성한다."""
    result = frame.copy(deep=True)
    original_index = result.index.copy()
    original_row_ids = result["row_id"].copy() if "row_id" in result else None
    seasons = result["season"].to_numpy(int)

    for prefix, spec in INSEASON_SPECS.items():
        id_column = spec["id_column"]
        rate_columns = spec["rate_columns"]
        cumulative = cumulative_tables[prefix]
        player_ids = result[id_column].to_numpy()

        # 현재·직전·전전 시즌 시작 상태의 행별 키 생성
        def keys(offset):
            return pd.MultiIndex.from_arrays(
                [player_ids, seasons - offset],
                names=[id_column, "season"],
            )

        keys_current = keys(0)
        keys_lag1 = keys(1)
        keys_lag2 = keys(2)
        lag1_n, lag1_rates = slice_career_interval(
            cumulative,
            keys_current,
            keys_lag1,
            rate_columns,
            global_priors,
            float(smoothing),
        )
        lag2_n, lag2_rates = slice_career_interval(
            cumulative,
            keys_lag1,
            keys_lag2,
            rate_columns,
            global_priors,
            float(smoothing),
        )
        older_state = cumulative.reindex(keys_lag2)
        older_n = np.nan_to_num(older_state["prior_n"].to_numpy(float), nan=0.0)
        main_rate = rate_columns[0]
        global_probability = float(global_priors[main_rate])
        older_success = older_n * np.nan_to_num(
            older_state[main_rate].to_numpy(float),
            nan=global_probability,
        )
        older_rate = (
            older_success + float(smoothing) * global_probability
        ) / (older_n + float(smoothing))

        for rate_column in rate_columns:
            result[f"{prefix}_lag1_{short_rate_name(rate_column)}"] = lag1_rates[rate_column]
        result[f"{prefix}_lag2_success"] = lag2_rates[main_rate]
        result[f"{prefix}_lag3p_success"] = older_rate
        result[f"{prefix}_lag1_n"] = lag1_n
        result[f"{prefix}_log_lag1_n"] = np.log1p(lag1_n)
        result[f"{prefix}_log_lag2_n"] = np.log1p(lag2_n)
        result[f"{prefix}_log_lag3p_n"] = np.log1p(older_n)
        result[f"{prefix}_trend"] = lag1_rates[main_rate] - lag2_rates[main_rate]
        result[f"{prefix}_lag1_vs_old"] = lag1_rates[main_rate] - older_rate
        result[f"{prefix}_vol"] = np.abs(lag1_rates[main_rate] - lag2_rates[main_rate])
        if f"{prefix}_in_success" in result:
            result[f"{prefix}_in_vs_lag1"] = (
                result[f"{prefix}_in_success"] - lag1_rates[main_rate]
            )

    missing = sorted(set(CAREER_PROFILE_FEATURE_COLUMNS) - set(result.columns))
    if missing:
        raise ValueError(f"커리어 프로파일 피처가 부족합니다: {missing}")
    if len(result) != len(frame) or not result.index.equals(original_index):
        raise ValueError("커리어 프로파일 생성 중 행 수 또는 인덱스가 바뀌었습니다.")
    if original_row_ids is not None and not result["row_id"].equals(original_row_ids):
        raise ValueError("커리어 프로파일 생성 중 row_id 순서가 바뀌었습니다.")
    return result


# 다음 시즌 추론용 선수별 고정 커리어 프로파일 표 생성
def build_next_season_career_lookup(
    cumulative,
    prefix,
    target_season,
    global_priors,
    smoothing=50.0,
):
    """다음 시즌 시작 전에 확정되는 선수별 lag 커리어 피처를 반환한다."""
    if prefix not in INSEASON_SPECS:
        raise ValueError(f"지원하지 않는 커리어 prefix입니다: {prefix}")
    spec = INSEASON_SPECS[prefix]
    id_column = spec["id_column"]
    rate_columns = spec["rate_columns"]
    player_ids = cumulative.index.get_level_values(0).unique().to_numpy()
    target_seasons = np.full(len(player_ids), int(target_season), dtype=int)

    def keys(offset):
        return pd.MultiIndex.from_arrays(
            [player_ids, target_seasons - offset],
            names=[id_column, "season"],
        )

    keys_current = keys(0)
    keys_lag1 = keys(1)
    keys_lag2 = keys(2)
    lag1_n, lag1_rates = slice_career_interval(
        cumulative,
        keys_current,
        keys_lag1,
        rate_columns,
        global_priors,
        float(smoothing),
    )
    lag2_n, lag2_rates = slice_career_interval(
        cumulative,
        keys_lag1,
        keys_lag2,
        rate_columns,
        global_priors,
        float(smoothing),
    )
    older_state = cumulative.reindex(keys_lag2)
    older_n = np.nan_to_num(older_state["prior_n"].to_numpy(float), nan=0.0)
    main_rate = rate_columns[0]
    global_probability = float(global_priors[main_rate])
    older_success = older_n * np.nan_to_num(
        older_state[main_rate].to_numpy(float),
        nan=global_probability,
    )
    older_rate = (
        older_success + float(smoothing) * global_probability
    ) / (older_n + float(smoothing))
    lookup = pd.DataFrame({id_column: player_ids})
    for rate_column in rate_columns:
        lookup[f"{prefix}_lag1_{short_rate_name(rate_column)}"] = lag1_rates[rate_column]
    lookup[f"{prefix}_lag2_success"] = lag2_rates[main_rate]
    lookup[f"{prefix}_lag3p_success"] = older_rate
    lookup[f"{prefix}_lag1_n"] = lag1_n
    lookup[f"{prefix}_log_lag1_n"] = np.log1p(lag1_n)
    lookup[f"{prefix}_log_lag2_n"] = np.log1p(lag2_n)
    lookup[f"{prefix}_log_lag3p_n"] = np.log1p(older_n)
    lookup[f"{prefix}_trend"] = lag1_rates[main_rate] - lag2_rates[main_rate]
    lookup[f"{prefix}_lag1_vs_old"] = lag1_rates[main_rate] - older_rate
    lookup[f"{prefix}_vol"] = np.abs(lag1_rates[main_rate] - lag2_rates[main_rate])
    return lookup


# 투수·타자 다음 시즌 커리어 lookup 묶음 생성
def build_next_season_career_lookups(
    cumulative_tables,
    target_season,
    global_priors,
    smoothing=50.0,
):
    """투수와 타자별 다음 시즌 고정 커리어 프로파일 표를 반환한다."""
    return {
        prefix: build_next_season_career_lookup(
            cumulative_tables[prefix],
            prefix,
            target_season,
            global_priors,
            smoothing,
        )
        for prefix in INSEASON_SPECS
    }
