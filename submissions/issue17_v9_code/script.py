import json
import os

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd


ID_COL = "row_id"
TARGET_COL = "control_success"
MODEL_DIR = "./model"

# 원본 문자열 범주의 학습·추론 공통 정수 매핑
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

# CatBoost 범주형으로 저장한 식별·상황 컬럼
CATEGORICAL_COLUMNS = [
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


# 평가 데이터와 제출 양식의 행·ID 정합성 검사
def load_evaluation_data(test_path, sample_path):
    """평가 test와 sample submission을 읽고 공식 행 순서를 검사한다."""
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    submission = pd.read_csv(sample_path, encoding="utf-8-sig")
    if ID_COL not in test.columns:
        raise ValueError("test 데이터에 row_id가 없다.")
    if submission.columns.tolist() != [ID_COL, TARGET_COL]:
        raise ValueError("제출 컬럼은 row_id, control_success 순서여야 한다.")
    if len(test) != len(submission):
        raise ValueError("test와 sample submission 행 수가 다르다.")
    if test[ID_COL].tolist() != submission[ID_COL].tolist():
        raise ValueError("test와 sample submission의 row_id 순서가 다르다.")
    return test, submission


# 문자열 범주와 야구 상황·최근 흐름 파생 피처 생성
def add_context_features(frame):
    """각 평가 행만 사용해 학습과 동일한 v9 상황 파생 피처를 생성한다."""
    result = frame.copy()
    top_bottom_raw = result["top_bottom"].astype("string")
    for column, mapping in STRING_CATEGORY_MAPS.items():
        result[column] = (
            result[column]
            .astype("string")
            .map(mapping)
            .fillna(-1)
            .astype("int32")
        )

    balls = result["balls_before"]
    strikes = result["strikes_before"]
    result["count_state"] = balls * 3 + strikes
    result["count_diff"] = balls - strikes
    result["ahead"] = (strikes > balls).astype("int8")
    result["full_count"] = ((balls == 3) & (strikes == 2)).astype("int8")
    result["two_strike"] = (strikes == 2).astype("int8")
    result["three_ball"] = (balls == 3).astype("int8")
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
    for column in CATEGORICAL_COLUMNS:
        result[column] = (
            pd.to_numeric(result[column], errors="coerce").fillna(-1).astype("int32")
        )
    return result


# 저장 prior와 현재 asof 누적 차이 기반 시즌 내 피처 생성
def add_inseason_features(frame, metadata):
    """학습 데이터로 고정한 prior 표와 현재 행만 사용해 2025 시즌 기록을 복원한다."""
    result = frame.copy()
    smoothing = float(metadata["smoothing"])
    global_priors = metadata["global_priors"]
    for prefix, spec in metadata["inseason_specs"].items():
        id_column = spec["id_column"]
        count_column = spec["count_column"]
        rate_columns = spec["rate_columns"]
        prior = pd.read_csv(
            os.path.join(MODEL_DIR, f"prior_{prefix}.csv"),
            encoding="utf-8",
        ).set_index(id_column)
        matched = prior.reindex(pd.Index(result[id_column]))
        current_n = pd.to_numeric(result[count_column], errors="coerce").fillna(0).to_numpy(float)
        prior_n = np.nan_to_num(matched["prior_n"].to_numpy(float), nan=0.0)
        prior_n = np.minimum(np.maximum(prior_n, 0.0), current_n)
        in_n = np.maximum(current_n - prior_n, 0.0)

        for rate_column in rate_columns:
            global_probability = float(global_priors[rate_column])
            current_rate = pd.to_numeric(result[rate_column], errors="coerce").to_numpy(float)
            prior_rate = matched[rate_column].to_numpy(float)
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
                in_success + smoothing * global_probability
            ) / (in_n + smoothing)
            result[f"{prefix}_prior_{short_name}"] = (
                prior_success + smoothing * global_probability
            ) / (prior_n + smoothing)
            result[f"{prefix}_in_{short_name}_vs_asof"] = (
                result[f"{prefix}_in_{short_name}"]
                - np.nan_to_num(current_rate, nan=global_probability)
            )

        result[f"{prefix}_in_n"] = in_n
        result[f"{prefix}_log_in_n"] = np.log1p(in_n)
        result[f"{prefix}_log_prior_n"] = np.log1p(prior_n)
        result[f"{prefix}_in_share"] = in_n / np.maximum(current_n, 1.0)
    return result


# 저장된 다음 시즌 선수별 커리어 프로파일 피처 결합
def add_career_profile_features(frame, metadata):
    """train-only 고정 lookup으로 직전·전전·과거 시즌 성적을 각 행에 결합한다."""
    result = frame.copy()
    global_priors = metadata["global_priors"]
    for prefix, spec in metadata["inseason_specs"].items():
        id_column = spec["id_column"]
        rate_columns = spec["rate_columns"]
        lookup = pd.read_csv(
            os.path.join(MODEL_DIR, f"career_{prefix}.csv"),
            encoding="utf-8",
        ).set_index(id_column)
        matched = lookup.reindex(pd.Index(result[id_column]))
        main_rate = rate_columns[0]
        main_global = float(global_priors[main_rate])
        for rate_column in rate_columns:
            short_name = (
                rate_column
                .replace("asof_pitcher_", "")
                .replace("asof_batter_", "")
                .replace("_rate", "")
            )
            column = f"{prefix}_lag1_{short_name}"
            result[column] = matched[column].fillna(
                float(global_priors[rate_column])
            ).to_numpy()
        for column in (f"{prefix}_lag2_success", f"{prefix}_lag3p_success"):
            result[column] = matched[column].fillna(main_global).to_numpy()
        for column in (
            f"{prefix}_lag1_n",
            f"{prefix}_log_lag1_n",
            f"{prefix}_log_lag2_n",
            f"{prefix}_log_lag3p_n",
            f"{prefix}_trend",
            f"{prefix}_lag1_vs_old",
            f"{prefix}_vol",
        ):
            result[column] = matched[column].fillna(0.0).to_numpy()
        result[f"{prefix}_in_vs_lag1"] = (
            result[f"{prefix}_in_success"] - result[f"{prefix}_lag1_success"]
        )
    return result


# 모델 클래스 목록에서 정답 1 확률 선택
def positive_class_probability(model, features):
    """classes_에서 정답 1의 위치를 찾아 올바른 확률 열을 반환한다."""
    classes = np.asarray(model.classes_)
    positions = np.flatnonzero(classes == 1)
    if positions.size != 1:
        raise ValueError("모델 클래스에 정답 1이 정확히 하나 있어야 한다.")
    return np.asarray(model.predict_proba(features))[:, int(positions[0])]


# 학습 데이터로 미리 고정한 logit 절편 보정
def apply_logit_offset(probability, offset):
    """평가 데이터 전체 분포를 보지 않고 각 행의 확률 수준만 이동한다."""
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped)) + float(offset)
    return 1 / (1 + np.exp(-logits))


# 두 seed CatBoost 앙상블 추론과 공식 제출 저장
def main():
    """비공개 평가 행을 독립적으로 추론해 output/submission.csv를 생성한다."""
    with open(os.path.join(MODEL_DIR, "metadata.json"), encoding="utf-8") as file:
        metadata = json.load(file)
    test, submission = load_evaluation_data(
        "./data/test.csv",
        "./data/sample_submission.csv",
    )
    features = add_inseason_features(test, metadata)
    features = add_career_profile_features(features, metadata)
    features = add_context_features(features)
    missing = [column for column in metadata["feature_columns"] if column not in features]
    if missing:
        raise ValueError(f"평가 데이터에 학습 피처가 없습니다: {missing}")
    weighted_probabilities = []
    weights = []
    for model_spec in metadata["models"]:
        model = CatBoostClassifier()
        model.load_model(os.path.join(MODEL_DIR, model_spec["filename"]))
        selected_input = features.loc[:, model_spec["feature_columns"]]
        weighted_probabilities.append(
            positive_class_probability(model, selected_input)
        )
        weights.append(float(model_spec["weight"]))
    weights = np.asarray(weights, dtype=float)
    if len(weights) == 0 or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("저장된 모델 가중치가 올바르지 않습니다.")
    probability = np.average(
        np.vstack(weighted_probabilities),
        axis=0,
        weights=weights,
    )
    probability = apply_logit_offset(probability, metadata["offset"])
    probability = np.clip(probability, 0.001, 0.999)
    if len(probability) != len(test) or not np.isfinite(probability).all():
        raise ValueError("예측 확률의 길이 또는 유한성 검사를 통과하지 못했습니다.")

    submission[TARGET_COL] = probability
    os.makedirs("./output", exist_ok=True)
    submission.to_csv("./output/submission.csv", index=False, encoding="utf-8")
    print(f"제출 저장 완료: {len(submission):,}행")
    print(f"예측 평균·표준편차: {probability.mean():.6f}, {probability.std():.6f}")
    print(f"예측 범위: {probability.min():.6f} ~ {probability.max():.6f}")


if __name__ == "__main__":
    main()
