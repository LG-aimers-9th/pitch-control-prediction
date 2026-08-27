import json

import numpy as np
import pandas as pd
import pytest

from src.features import build_feature_groups, build_features
from src.modeling import (blend_predictions, encode_categories_from_training,
                          apply_logit_intercept,
                          estimate_robust_target_rate,
                          find_best_logit_intercept,
                          find_best_simplex_weights,
                          find_best_two_model_weight,
                          find_logit_offset_for_mean,
                          make_config_fingerprint, make_recency_weights,
                          make_temporal_folds, shrink_probabilities,
                          summarize_tuning_briers, time_holdout_split,
                          weighted_probability_ensemble,
                          weighted_season_score, positive_class_probability)
from src.utils import (EXPERIMENT_COLUMNS, brier_score, brier_skill_score,
                       evaluate_predictions, make_calibration_table,
                       record_experiment, save_submission, summarize_fold_scores,
                       validate_prediction_inputs, validate_submission)


# 테스트용 원본 피처 데이터 생성
def make_feature_frame(row_ids=("a", "b")):
    return pd.DataFrame({
        "row_id": row_ids, "balls_before": [3, 1], "strikes_before": [2, 1],
        "num_runners_on": [0, 2], "runner_on_1b": [0, 1],
        "runner_on_2b": [0, 1], "runner_on_3b": [0, 0],
        "score_diff_pitcher_team": [-1, 3], "inning": [8, 4], "li": [2.0, 0.8],
        "asof_pitcher_n": [10, 20], "asof_batter_n": [5, 15],
        "asof_pitcher_prev1_game_success_rate": [0.7, 0.4],
        "asof_pitcher_prev3_game_success_rate": [0.6, 0.45],
        "asof_pitcher_prev5_game_success_rate": [0.5, 0.5],
        "asof_pitcher_prev1_game_middle_rate": [0.3, 0.2],
        "asof_pitcher_prev3_game_middle_rate": [0.25, 0.25],
        "asof_pitcher_prev5_game_middle_rate": [0.2, 0.3],
        "asof_pitcher_pitchmix_n": [8, 18],
        "asof_pitcher_fastball_rate": [0.6, 0.4],
        "asof_pitcher_breaking_rate": [0.3, 0.4],
        "asof_pitcher_offspeed_rate": [0.1, 0.2],
        "pitcher_hand": ["R", "L"], "batter_hand": ["R", "R"],
    })


# 완벽한 예측과 평균 상수 예측의 Brier 계열 지표 확인
def test_brier_metrics():
    y_true = np.array([0, 1, 0, 1])
    assert brier_score(y_true, y_true) == 0.0
    assert brier_skill_score(y_true, y_true) == 100000.0
    assert np.isclose(brier_skill_score(y_true, np.full(len(y_true), y_true.mean())), 0.0)


# 공통 평가 함수의 네 가지 지표 반환 확인
def test_evaluate_predictions_returns_common_metrics():
    scores = evaluate_predictions([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert set(scores) == {"brier", "bss", "log_loss", "roc_auc"}
    assert all(np.isfinite(value) for value in scores.values())


# 잘못된 예측 입력과 단일 클래스 거부 확인
def test_prediction_validation_errors():
    with pytest.raises(ValueError, match="0~1"):
        validate_prediction_inputs([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError, match="길이"):
        validate_prediction_inputs([0, 1], [0.2])
    with pytest.raises(ValueError, match="NaN 또는 무한대"):
        validate_prediction_inputs([0, 1], [0.2, np.nan])
    with pytest.raises(ValueError, match="하나의 클래스"):
        evaluate_predictions([1, 1], [0.8, 0.9])


# Calibration Curve 구간 통계 생성 확인
def test_calibration_table():
    table = make_calibration_table([0, 1, 0, 1], [0.1, 0.4, 0.6, 0.9], n_bins=2)
    assert list(table.columns) == ["bin", "count", "mean_predicted_probability", "observed_success_rate"]
    assert table["count"].sum() == 4


# Fold별 점수 평균과 표준편차 집계 확인
def test_fold_score_summary():
    scores = [{"brier": 0.2, "roc_auc": 0.7}, {"brier": 0.1, "roc_auc": 0.9}]
    summary = summarize_fold_scores(scores)
    assert summary["folds"] == scores
    assert np.isclose(summary["mean"]["brier"], 0.15)
    assert np.isclose(summary["std"]["roc_auc"], 0.1)


# 시간 Fold의 미래 데이터 제외 확인
def test_temporal_folds_only_use_past():
    frame = pd.DataFrame({"season": [2019, 2020, 2021, 2022, 2023]})
    for train_idx, valid_idx in make_temporal_folds(frame):
        assert frame.iloc[train_idx]["season"].max() < frame.iloc[valid_idx]["season"].min()


# 시간 Fold의 누락 시즌과 잘못된 행 순서 감지 확인
def test_temporal_fold_errors():
    with pytest.raises(ValueError, match="데이터에 없습니다"):
        make_temporal_folds(pd.DataFrame({"season": [2019, 2020, 2022]}), (2021,))
    with pytest.raises(ValueError, match="오름차순"):
        make_temporal_folds(pd.DataFrame({"season": [2019, 2021, 2020]}), (2021,))


# 2024년 홀드아웃과 이전 시즌 학습 분리 확인
def test_time_holdout_split():
    frame = pd.DataFrame({"season": [2022, 2023, 2024], "value": [1, 2, 3]})
    train, valid = time_holdout_split(frame)
    assert train["season"].tolist() == [2022, 2023]
    assert valid["season"].tolist() == [2024]
    assert train.index.tolist() == [0, 1] and valid.index.tolist() == [2]


# 최근 시즌 학습 가중치의 감쇠·하한·최신 시즌 기준 확인
def test_make_recency_weights():
    weights = make_recency_weights([2019, 2020, 2021, 2022], decay=0.5, minimum=0.2)
    np.testing.assert_allclose(weights, [0.2, 0.25, 0.5, 1.0])
    with pytest.raises(ValueError, match="decay"):
        make_recency_weights([2022, 2023], decay=0)


# 최근 시즌 점수 가중 평균과 시즌 구성 오류 확인
def test_weighted_season_score():
    score = weighted_season_score({2023: 100.0, 2024: 200.0}, {2023: 0.3, 2024: 0.7})
    assert np.isclose(score, 170.0)
    with pytest.raises(ValueError, match="시즌 구성"):
        weighted_season_score({2023: 100.0}, {2024: 1.0})


# 모델 확률의 기준 확률 방향 축소와 alpha 오류 확인
def test_shrink_probabilities():
    result = shrink_probabilities([0.2, 0.8], base_probability=0.5, alpha=0.5)
    np.testing.assert_allclose(result, [0.35, 0.65])
    with pytest.raises(ValueError, match="alpha"):
        shrink_probabilities([0.2, 0.8], base_probability=0.5, alpha=1.5)


# 키 순서와 무관한 Optuna 실험 설정 지문 확인
def test_make_config_fingerprint():
    first = make_config_fingerprint({"seed": 42, "folds": [2021, 2022]})
    second = make_config_fingerprint({"folds": [2021, 2022], "seed": 42})
    assert first == second and len(first) == 64
    with pytest.raises(ValueError, match="비어 있지 않은"):
        make_config_fingerprint({})


# Optuna Fold Brier의 평균·안정성·최악값 집계 확인
def test_summarize_tuning_briers():
    summary = summarize_tuning_briers([0.24, 0.25, 0.26])
    assert np.isclose(summary["mean"], 0.25)
    assert np.isclose(summary["std"], np.std([0.24, 0.25, 0.26]))
    assert np.isclose(summary["worst"], 0.26)
    with pytest.raises(ValueError, match="0~1"):
        summarize_tuning_briers([0.2, 1.1])


# LightGBM 범주 변환의 학습 기준과 미확인 범주 처리 확인
def test_encode_categories_from_training():
    train = pd.DataFrame({"category": ["A", "B", "A"], "value": [1.0, 2.0, 3.0]})
    valid = pd.DataFrame({"category": ["B", "C"], "value": [4.0, 5.0]})
    encoded_train, encoded_valid = encode_categories_from_training(
        train,
        valid,
        ["category"],
    )
    assert encoded_train["category"].tolist() == [0, 1, 0]
    assert encoded_valid["category"].tolist() == [1, -1]
    assert encoded_train["value"].tolist() == train["value"].tolist()
    with pytest.raises(ValueError, match="컬럼과 순서"):
        encode_categories_from_training(train, valid[["value", "category"]], ["category"])


# 모델 classes_ 순서와 무관한 정답 클래스 1 확률 선택 확인
def test_positive_class_probability():
    class DummyModel:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.array([[0.7, 0.3], [0.2, 0.8]])

    np.testing.assert_allclose(
        positive_class_probability(DummyModel(), [[1], [2]]),
        [0.7, 0.2],
    )


# 비음수 합계 1 앙상블과 잘못된 가중치 거부 확인
def test_weighted_probability_ensemble():
    probability = weighted_probability_ensemble(
        {"rf": [0.2, 0.8], "lgbm": [0.4, 0.6]},
        {"rf": 0.25, "lgbm": 0.75},
    )
    np.testing.assert_allclose(probability, [0.35, 0.65])
    with pytest.raises(ValueError, match="합은 1"):
        weighted_probability_ensemble(
            {"rf": [0.2], "lgbm": [0.4]},
            {"rf": 0.2, "lgbm": 0.2},
        )


# Brier 최소 두 모델 가중치의 약한 모델 제외 확인
def test_find_best_two_model_weight():
    result = find_best_two_model_weight(
        [0, 1, 0, 1],
        [0.1, 0.9, 0.2, 0.8],
        [0.4, 0.6, 0.4, 0.6],
        step=0.1,
    )
    assert result["first_weight"] == 1.0


# 여러 모델 연속 가중치에서 약한 예측의 0 가중치 허용 확인
def test_find_best_simplex_weights():
    result = find_best_simplex_weights(
        [0, 1, 0, 1],
        {
            "strong": [0.1, 0.9, 0.2, 0.8],
            "weak": [0.5, 0.5, 0.5, 0.5],
            "reverse": [0.9, 0.1, 0.8, 0.2],
        },
    )
    assert result["weights"]["strong"] > 0.99
    assert result["weights"]["reverse"] < 1e-6


# logit 절편의 확률 이동과 최적 편향 감소 확인
def test_logit_intercept_calibration():
    shifted = apply_logit_intercept([0.4, 0.6], intercept=-0.2)
    assert shifted.mean() < 0.5
    result = find_best_logit_intercept(
        [0, 0, 1, 0],
        [0.4, 0.5, 0.6, 0.5],
        lower=-0.5,
        upper=0.0,
        step=0.01,
    )
    assert result["intercept"] < 0


# 시즌·월 로버스트 목표 추정과 학습 예측 평균 offset 확인
def test_robust_target_and_blind_offset():
    rows = []
    for season, rate in ((2021, 0.55), (2022, 0.53), (2023, 0.51)):
        for month in (3, 4):
            for index in range(100):
                rows.append(
                    {
                        "season": season,
                        "game_month": month,
                        "control_success": int(index < rate * 100),
                    }
                )
    frame = pd.DataFrame(rows)
    result = estimate_robust_target_rate(frame, target_year=2024)
    assert result["mode"] == "extrap"
    assert 0.47 < result["target_rate"] < 0.51
    probability = np.array([0.45, 0.50, 0.55])
    offset = find_logit_offset_for_mean(probability, 0.48)
    assert np.isclose(apply_logit_intercept(probability, offset).mean(), 0.48)


# 피처 생성 후 행·식별자 순서와 원본 불변 확인
def test_feature_generation_integrity():
    source = make_feature_frame()
    original = source.copy(deep=True)
    featured = build_features(source, "engineered")
    assert len(featured) == len(source)
    assert featured["row_id"].tolist() == source["row_id"].tolist()
    pd.testing.assert_frame_equal(source, original)


# train과 test의 동일 피처 컬럼 생성 확인
def test_train_and_test_receive_same_features():
    train = build_features(make_feature_frame(("train-a", "train-b")), "engineered")
    test = build_features(make_feature_frame(("test-a", "test-b")), "engineered")
    assert train.columns.tolist() == test.columns.tolist()


# V2-A~E 피처 그룹의 순차 누적과 실험 채택 best 그룹 확인
def test_feature_versions_accumulate_in_order():
    source = make_feature_frame()
    version_columns = {
        version: set(build_features(source, version).columns)
        for version in (
            "raw",
            "v2_a_count",
            "v2_b_runners",
            "v2_c_pressure",
            "v2_d_recent",
            "v2_e_experience_matchup",
            "best",
        )
    }

    assert version_columns["raw"] < version_columns["v2_a_count"]
    assert version_columns["v2_a_count"] < version_columns["v2_b_runners"]
    assert version_columns["v2_b_runners"] < version_columns["v2_c_pressure"]
    assert version_columns["v2_c_pressure"] < version_columns["v2_d_recent"]
    assert version_columns["v2_d_recent"] < version_columns["v2_e_experience_matchup"]
    expected_best_columns = set(
        build_feature_groups(source, ["experience_matchup"]).columns
    )
    assert version_columns["best"] == expected_best_columns


# 주요 야구 상황 피처의 예상 값 확인
def test_engineered_feature_values():
    featured = build_features(make_feature_frame(), "v2_e_experience_matchup")

    assert featured["count_state"].tolist() == ["3-2", "1-1"]
    assert featured["is_full_count"].tolist() == [1, 0]
    assert featured["is_empty_base"].tolist() == [1, 0]
    assert featured["is_risp"].tolist() == [0, 1]
    assert featured["late_close_pressure"].tolist() == [1, 0]
    assert featured["is_high_leverage"].tolist() == [1, 0]
    assert np.isclose(featured.loc[0, "pitcher_success_trend_1v5"], 0.2)
    assert np.isclose(featured.loc[0, "pitchmix_concentration"], 0.6)
    assert featured["same_hand_matchup"].tolist() == [1, 0]


# 채택된 그룹만 누적하는 순차 피처 선택용 함수 확인
def test_build_selected_feature_groups():
    source = make_feature_frame()
    featured = build_feature_groups(source, ("count", "pressure"))

    assert "count_state" in featured.columns
    assert "late_close_pressure" in featured.columns
    assert "is_risp" not in featured.columns
    assert "pitcher_success_trend_1v5" not in featured.columns

    with pytest.raises(ValueError, match="지원하지 않는 피처 그룹"):
        build_feature_groups(source, ("unknown",))


# 정상 앙상블과 오류 입력 처리 확인
def test_blend_predictions_and_errors():
    np.testing.assert_allclose(blend_predictions([0.2, 0.8], [0.4, 0.6]), [0.3, 0.7])
    with pytest.raises(ValueError, match="가중치"):
        blend_predictions([0.2], [0.4], 1.1)
    with pytest.raises(ValueError, match="길이"):
        blend_predictions([0.2], [0.4, 0.6])


# 정상 제출과 잘못된 제출 형식 처리 확인
def test_submission_validation():
    test = pd.DataFrame({"row_id": ["a", "b"]})
    valid = pd.DataFrame({"row_id": ["a", "b"], "control_success": [0.3, 0.7]})
    assert validate_submission(valid, test)
    with pytest.raises(ValueError, match="컬럼"):
        validate_submission(pd.DataFrame({"row_id": ["a", "b"], "prediction": [0.3, 0.7]}), test)
    with pytest.raises(ValueError, match="row_id"):
        validate_submission(pd.DataFrame({"row_id": ["b", "a"], "control_success": [0.3, 0.7]}), test)
    with pytest.raises(ValueError, match="0~1"):
        validate_submission(pd.DataFrame({"row_id": ["a", "b"], "control_success": [0.3, 1.7]}), test)


# 중복 식별자와 유한하지 않은 제출 확률 거부 확인
def test_submission_rejects_duplicate_and_non_finite_values():
    with pytest.raises(ValueError, match="중복"):
        validate_submission(pd.DataFrame({"row_id": ["a", "a"], "control_success": [0.3, 0.7]}),
                            pd.DataFrame({"row_id": ["a", "a"]}))
    with pytest.raises(ValueError, match="NaN"):
        validate_submission(pd.DataFrame({"row_id": ["a"], "control_success": [np.nan]}),
                            pd.DataFrame({"row_id": ["a"]}))


# 검증 성공 이후 제출 파일 저장 확인
def test_save_submission(tmp_path):
    test = pd.DataFrame({"row_id": ["a", "b"]})
    submission = pd.DataFrame({"row_id": ["a", "b"], "control_success": [0.3, 0.7]})
    output = save_submission(submission, test, tmp_path / "submission.csv")
    pd.testing.assert_frame_equal(pd.read_csv(output), submission)


# 실험 CSV 자동 생성과 기존 기록 보존 확인
def test_record_experiment_appends_rows(tmp_path):
    output = tmp_path / "outputs" / "experiments.csv"
    common = {"version": "V0", "model": "CatBoost", "feature_version": "raw",
              "validation": "2024 holdout", "parameters": {"depth": 6},
              "brier": 0.2, "bss": 1000.0, "log_loss": 0.6, "roc_auc": 0.7,
              "fold_std": 0.01, "training_seconds": 12.3, "seed": 42,
              "selected": False, "notes": "baseline"}
    record_experiment(output, experiment_name="first", **common)
    records = record_experiment(output, experiment_name="second", **common)
    assert len(records) == 2 and list(records.columns) == EXPERIMENT_COLUMNS
    assert records["experiment_name"].tolist() == ["first", "second"]
    assert json.loads(records.loc[0, "parameters"]) == common["parameters"]
