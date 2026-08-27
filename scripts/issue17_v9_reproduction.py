"""공개 988점 v9을 시간 검증하고 재학습 가능한 코드 제출로 생성하는 스크립트."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile

from catboost import CatBoostClassifier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 프로젝트 공통 모듈 검색 경로 등록
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import (  # noqa: E402
    apply_logit_intercept,
    estimate_robust_target_rate,
    find_best_simplex_weights,
    find_logit_offset_for_mean,
    positive_class_probability,
)
from src.utils import (  # noqa: E402
    ID_COL,
    TARGET_COL,
    evaluate_predictions,
    find_data_dir,
    load_competition_data,
    set_seed,
)
from src.v9_features import (  # noqa: E402
    CAREER_PROFILE_FEATURE_COLUMNS,
    INSEASON_SPECS,
    V9_CATEGORICAL_COLUMNS,
    add_inseason_features,
    add_career_profile_features,
    add_v9_context_features,
    build_career_cumulative_tables,
    build_end_of_history_priors,
    build_next_season_career_lookups,
    build_season_start_priors,
    calculate_inseason_global_priors,
)


# v9 제출 모델에서 확인한 재현 설정
SEEDS = (1, 2)
FULL_ITERATIONS = 300
SMOKE_ITERATIONS = 40
SMOOTHING = 50.0
THREADS = 6
VALIDATION_SEASON = 2024
set_seed(42)

# v9에서 원본 47개 뒤에 추가한 상황 파생 피처 순서
CONTEXT_FEATURE_COLUMNS = [
    "count_state",
    "count_diff",
    "ahead",
    "full_count",
    "two_strike",
    "three_ball",
    "hand_match",
    "scoring_pos",
    "late_close",
    "abs_score_diff",
    "we_pitcher",
    "log_li",
    "form_1_vs_all",
    "form_3_vs_all",
    "form_5_vs_all",
    "mid_1_vs_all",
    "mid_3_vs_all",
    "pb_gap",
    "log_pn",
    "log_bn",
    "p_new",
    "b_new",
]

# 투수·타자의 시즌 내 누적 피처 순서
INSEASON_FEATURE_COLUMNS = [
    "p_in_success",
    "p_prior_success",
    "p_in_success_vs_asof",
    "p_in_middle",
    "p_prior_middle",
    "p_in_middle_vs_asof",
    "p_in_reverse",
    "p_prior_reverse",
    "p_in_reverse_vs_asof",
    "p_in_n",
    "p_log_in_n",
    "p_log_prior_n",
    "p_in_share",
    "b_in_success",
    "b_prior_success",
    "b_in_success_vs_asof",
    "b_in_middle",
    "b_prior_middle",
    "b_in_middle_vs_asof",
    "b_in_n",
    "b_log_in_n",
    "b_log_prior_n",
    "b_in_share",
]

# 투수·타자 시즌 내 피처의 개별 제거 실험 구분
PITCHER_INSEASON_FEATURE_COLUMNS = [
    column for column in INSEASON_FEATURE_COLUMNS if column.startswith("p_")
]
BATTER_INSEASON_FEATURE_COLUMNS = [
    column for column in INSEASON_FEATURE_COLUMNS if column.startswith("b_")
]

# 이슈 17 산출물과 제출 패키지 경로
OUTPUT_DIR = PROJECT_ROOT / "outputs"
IMAGE_DIR = PROJECT_ROOT / "docs" / "images"
PACKAGE_DIR = PROJECT_ROOT / "submissions" / "issue17_v9_code"
MODEL_DIR = PACKAGE_DIR / "model"
RESULT_PATH = OUTPUT_DIR / "issue17_v9_validation.json"
PREDICTION_PATH = OUTPUT_DIR / "issue17_v9_validation_predictions.csv"
COMPARISON_PATH = OUTPUT_DIR / "issue17_v9_comparison.csv"
GRAPH_PATH = IMAGE_DIR / "issue17_v9_comparison.png"
ZIP_PATH = PROJECT_ROOT / "submissions" / "submission_issue17_v9.zip"


# 실행 단계와 검증 규모 인자 정의
def parse_args():
    """검증·최종 단계와 전체·스모크 실행 규모를 읽는다."""
    parser = argparse.ArgumentParser(description="이슈 17 v9 재현·개선 실행")
    parser.add_argument(
        "--stage",
        choices=("validate", "final", "all"),
        default="validate",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
    )
    parser.add_argument(
        "--include-ablation",
        action="store_true",
        help="원본·상황·시즌 내 피처 그룹의 제거 실험까지 실행",
    )
    return parser.parse_args()


# v9 CatBoost 모델 설정 생성
def make_v9_catboost(seed, iterations, verbose=100):
    """988점 제출 모델에서 확인한 규제·샘플링 설정을 반환한다."""
    return CatBoostClassifier(
        iterations=iterations,
        learning_rate=0.05032668635,
        depth=5,
        l2_leaf_reg=30.44586372,
        random_strength=1.0,
        boosting_type="Plain",
        bootstrap_type="Bernoulli",
        subsample=0.7980170846,
        loss_function="Logloss",
        eval_metric="BrierScore",
        random_seed=int(seed),
        allow_writing_files=False,
        thread_count=THREADS,
        verbose=verbose,
    )


# 재현 가능한 시즌별 스모크 표본 생성
def sample_for_mode(frame, mode, rows_per_season=10000):
    """스모크 모드에서만 시즌별 같은 상한으로 행을 표본 추출한다."""
    if mode == "full":
        return frame.reset_index(drop=True).copy()
    sampled = []
    for season, group in frame.groupby("season", sort=True):
        sampled.append(
            group.sample(
                n=min(len(group), rows_per_season),
                random_state=42 + int(season),
            )
        )
    return (
        pd.concat(sampled)
        .sort_values(["season", ID_COL], kind="stable")
        .reset_index(drop=True)
    )


# 학습·검증의 v9 92개와 B+ 117개 피처·prior 표 생성
def build_temporal_feature_sets(train_raw, valid_raw, base_feature_columns):
    """학습 시즌만으로 prior를 만들고 다음 시즌에 같은 피처를 적용한다."""
    global_priors = calculate_inseason_global_priors(train_raw)
    training_priors = {
        prefix: build_season_start_priors(train_raw, prefix)
        for prefix in INSEASON_SPECS
    }
    validation_priors = {
        prefix: build_end_of_history_priors(train_raw, prefix)
        for prefix in INSEASON_SPECS
    }
    career_tables = build_career_cumulative_tables(
        train_raw,
        target_season=int(valid_raw["season"].max()),
    )

    # 학습 행의 해당 시즌 시작 prior 기반 시즌 내 피처 생성
    train_features = add_inseason_features(
        train_raw,
        training_priors,
        global_priors,
        smoothing=SMOOTHING,
        join_on_season=True,
    )
    train_features = add_career_profile_features(
        train_features,
        career_tables,
        global_priors,
        smoothing=SMOOTHING,
    )
    train_features = add_v9_context_features(train_features)

    # 검증 시즌 이전 학습 종료 prior 기반 시즌 내 피처 생성
    valid_features = add_inseason_features(
        valid_raw,
        validation_priors,
        global_priors,
        smoothing=SMOOTHING,
        join_on_season=False,
    )
    valid_features = add_career_profile_features(
        valid_features,
        career_tables,
        global_priors,
        smoothing=SMOOTHING,
    )
    valid_features = add_v9_context_features(valid_features)

    full_feature_columns = [
        *base_feature_columns,
        *CONTEXT_FEATURE_COLUMNS,
        *INSEASON_FEATURE_COLUMNS,
    ]
    missing = sorted(
        set(full_feature_columns)
        - set(train_features.columns)
        | set(full_feature_columns)
        - set(valid_features.columns)
    )
    if missing:
        raise ValueError(f"v9 생성 피처가 부족합니다: {missing}")
    if len(full_feature_columns) != 92:
        raise ValueError(f"v9 최종 피처 수는 92개여야 합니다: {len(full_feature_columns)}")
    bplus_feature_columns = [
        *full_feature_columns,
        *CAREER_PROFILE_FEATURE_COLUMNS,
    ]
    if len(bplus_feature_columns) != 117:
        raise ValueError(f"B+ 최종 피처 수는 117개여야 합니다: {len(bplus_feature_columns)}")
    return (
        train_features,
        valid_features,
        full_feature_columns,
        bplus_feature_columns,
        global_priors,
        validation_priors,
    )


# 한 피처 그룹·seed의 학습과 최근 학습 시즌·검증 확률 생성
def fit_validation_model(
    train_features,
    valid_features,
    feature_columns,
    seed,
    iterations,
):
    """한 v9 후보를 학습하고 정답 클래스 1의 검증 확률을 반환한다."""
    categorical_columns = [
        column for column in V9_CATEGORICAL_COLUMNS if column in feature_columns
    ]
    model = make_v9_catboost(seed, iterations, verbose=False)
    print(
        f"검증 학습 시작: 피처 {len(feature_columns)}개, seed {seed}, "
        f"최대 {iterations}회",
        flush=True,
    )
    started_at = perf_counter()
    model.fit(
        train_features.loc[:, feature_columns],
        train_features[TARGET_COL],
        cat_features=categorical_columns,
        verbose=False,
    )
    probability = positive_class_probability(
        model,
        valid_features.loc[:, feature_columns],
    )
    latest_mask = train_features["season"] == train_features["season"].max()
    latest_probability = positive_class_probability(
        model,
        train_features.loc[latest_mask, feature_columns],
    )
    elapsed = perf_counter() - started_at
    print(
        f"검증 학습 완료: 피처 {len(feature_columns)}개, seed {seed}, "
        f"tree {model.tree_count_}개, {elapsed:.1f}초",
        flush=True,
    )
    del model
    gc.collect()
    return probability, latest_probability, iterations, elapsed


# 검증 지표와 예측 분포의 한 행 요약 생성
def make_comparison_row(model_name, y_true, probability, seconds):
    """공통 확률 지표와 평균·표준편차·실행 시간을 한 행으로 반환한다."""
    return {
        "model": model_name,
        **evaluate_predictions(y_true, probability),
        "prediction_mean": float(np.mean(probability)),
        "prediction_std": float(np.std(probability)),
        "training_seconds": float(seconds),
    }


# 2024 홀드아웃 피처 제거·두 seed·추세 보정 검증
def run_validation(train, base_feature_columns, mode, include_ablation):
    """v9 피처와 seed 앙상블을 같은 시간 홀드아웃에서 비교한다."""
    validation_source = train.loc[train["season"] == VALIDATION_SEASON].copy()
    training_source = train.loc[train["season"] < VALIDATION_SEASON].copy()
    training_source = sample_for_mode(training_source, mode)
    validation_source = sample_for_mode(validation_source, mode)
    iterations = FULL_ITERATIONS if mode == "full" else SMOKE_ITERATIONS
    (
        train_features,
        valid_features,
        full_feature_columns,
        bplus_feature_columns,
        _,
        _,
    ) = build_temporal_feature_sets(
        training_source,
        validation_source,
        base_feature_columns,
    )
    y_valid = valid_features[TARGET_COL].to_numpy(dtype="int8")
    predictions = pd.DataFrame(
        {
            ID_COL: valid_features[ID_COL].to_numpy(),
            TARGET_COL: y_valid,
        }
    )
    comparison_rows = []
    best_iterations = {}
    candidate_probabilities = {}

    latest_candidate_probabilities = {}

    # 피처 구성이 다른 상황 중심 CatBoost의 제거 실험 후보 생성
    context_columns = [*base_feature_columns, *CONTEXT_FEATURE_COLUMNS]

    # 원본·상황 피처 제거 실험 실행
    if include_ablation:
        ablation_sets = {
            "Raw 47": base_feature_columns,
            "Raw + Context": context_columns,
            "Context + Pitcher In-season": [
                *context_columns,
                *PITCHER_INSEASON_FEATURE_COLUMNS,
            ],
        }
        for name, columns in ablation_sets.items():
            probability, _, tree_count, seconds = fit_validation_model(
                train_features,
                valid_features,
                columns,
                seed=SEEDS[0],
                iterations=iterations,
            )
            key = name.lower().replace(" ", "_").replace("+", "plus")
            predictions[f"{key}_probability"] = probability
            comparison_rows.append(
                make_comparison_row(name, y_valid, probability, seconds)
            )
            best_iterations[key] = int(tree_count)

    # 공개 990점 v9 92개 피처 seed 1 예측 생성
    probability, latest_probability, tree_count, seconds = fit_validation_model(
        train_features,
        valid_features,
        full_feature_columns,
        seed=SEEDS[0],
        iterations=iterations,
    )
    candidate_probabilities["v9_seed_1"] = probability
    latest_candidate_probabilities["v9_seed_1"] = latest_probability
    predictions["v9_seed_1_probability"] = probability
    comparison_rows.append(
        make_comparison_row("V9 92 · seed 1", y_valid, probability, seconds)
    )
    best_iterations["v9_seed_1"] = int(tree_count)

    # 세 검증 구간에서 모두 좋아진 B+ 117개 피처의 두 seed 예측 생성
    bplus_probabilities = []
    for seed in SEEDS:
        probability, latest_probability, tree_count, seconds = fit_validation_model(
            train_features,
            valid_features,
            bplus_feature_columns,
            seed=seed,
            iterations=iterations,
        )
        bplus_probabilities.append(probability)
        candidate_probabilities[f"bplus_seed_{seed}"] = probability
        latest_candidate_probabilities[f"bplus_seed_{seed}"] = latest_probability
        predictions[f"bplus_seed_{seed}_probability"] = probability
        comparison_rows.append(
            make_comparison_row(f"B+ 117 · seed {seed}", y_valid, probability, seconds)
        )
        best_iterations[f"bplus_seed_{seed}"] = int(tree_count)

    # B+ 같은 피처의 두 seed 단순 평균을 사용한 분산 감소
    ensemble_probability = np.mean(bplus_probabilities, axis=0)
    predictions["bplus_seed_ensemble_probability"] = ensemble_probability
    comparison_rows.append(
        make_comparison_row("B+ 117 · seed ensemble", y_valid, ensemble_probability, 0.0)
    )

    # 피처가 다른 CatBoost와 두 seed를 함께 사용하는 비음수 최적 앙상블
    weight_result = find_best_simplex_weights(y_valid, candidate_probabilities)
    selected_probability = sum(
        weight_result["weights"][name] * probability
        for name, probability in candidate_probabilities.items()
    )
    selected_latest_probability = sum(
        weight_result["weights"][name] * probability
        for name, probability in latest_candidate_probabilities.items()
    )
    predictions["selected_ensemble_probability"] = selected_probability
    comparison_rows.append(
        make_comparison_row(
            "Selected feature-seed ensemble",
            y_valid,
            selected_probability,
            0.0,
        )
    )

    # 검증 정답을 보지 않은 과거 시즌 추세 기반 확률 수준 보정
    target_result = estimate_robust_target_rate(
        training_source,
        target_year=VALIDATION_SEASON,
    )
    estimated_2024_rate = target_result["target_rate"]
    anchor_mean = float(np.mean(selected_latest_probability))
    capped_target = min(anchor_mean, max(estimated_2024_rate, anchor_mean - 0.08))
    trend_offset = (
        find_logit_offset_for_mean(selected_latest_probability, capped_target)
        if capped_target < anchor_mean - 1e-9
        else 0.0
    )
    trend_probability = apply_logit_intercept(selected_probability, trend_offset)
    predictions["trend_calibrated_probability"] = trend_probability
    comparison_rows.append(
        make_comparison_row("Selected ensemble · blind calibrated", y_valid, trend_probability, 0.0)
    )

    # 최종 2025 목표 성공률은 전체 학습 뒤 같은 로버스트 방식으로 다시 계산
    target_2025 = estimate_robust_target_rate(train, target_year=2025)["target_rate"]
    comparison = pd.DataFrame(comparison_rows).sort_values("brier")
    correlation = float(np.corrcoef(bplus_probabilities)[0, 1])
    result = {
        "mode": mode,
        "validation_season": VALIDATION_SEASON,
        "training_rows": int(len(training_source)),
        "validation_rows": int(len(validation_source)),
        "feature_count": len(full_feature_columns),
        "feature_columns": full_feature_columns,
        "bplus_feature_count": len(bplus_feature_columns),
        "bplus_feature_columns": bplus_feature_columns,
        "categorical_columns": V9_CATEGORICAL_COLUMNS,
        "best_iterations": best_iterations,
        "ensemble_weights": weight_result["weights"],
        "seed_correlation": correlation,
        "validation_prediction_mean": float(np.mean(selected_probability)),
        "training_latest_prediction_mean": anchor_mean,
        "estimated_2024_rate_from_past": estimated_2024_rate,
        "capped_validation_target": capped_target,
        "actual_2024_rate": float(np.mean(y_valid)),
        "validation_trend_offset": trend_offset,
        "target_2025": target_2025,
        "comparison": comparison.to_dict(orient="records"),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTION_PATH, index=False, encoding="utf-8-sig")
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")
    with RESULT_PATH.open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, ensure_ascii=False, indent=2)
    print(comparison.to_string(index=False), flush=True)
    print(
        f"seed 상관계수={correlation:.6f}, "
        f"선택 가중치={weight_result['weights']}, "
        f"2025 목표 성공률={target_2025:.6f}, "
        f"검증 offset={trend_offset:.6f}",
        flush=True,
    )
    save_comparison_graph(comparison)
    return result


# v9 후보별 BSS와 확률 분산 비교 그래프 저장
def save_comparison_graph(comparison):
    """피처·seed·보정 후보의 BSS와 예측 표준편차를 한 이미지로 저장한다."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ordered = comparison.sort_values("brier", ascending=False)
    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].barh(ordered["model"], ordered["bss"], color="royalblue")
    axes[0].set_title("2024 Brier Skill Score")
    axes[0].set_xlabel("BSS (higher is better)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(ordered["model"], ordered["prediction_std"], color="seagreen")
    axes[1].set_title("Prediction Separation")
    axes[1].set_xlabel("Probability standard deviation")
    axes[1].grid(axis="x", alpha=0.25)
    figure.suptitle("Issue 17: Reproducible v9 Improvements", fontweight="bold")
    figure.tight_layout()
    figure.savefig(GRAPH_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


# 전체 학습용 92개·B+ 117개 피처와 2025 prior 표 생성
def build_final_training_features(train, base_feature_columns):
    """전체 학습 행의 시즌 내 피처와 2025 추론용 종료 prior를 생성한다."""
    global_priors = calculate_inseason_global_priors(train)
    training_priors = {
        prefix: build_season_start_priors(train, prefix)
        for prefix in INSEASON_SPECS
    }
    final_priors = {
        prefix: build_end_of_history_priors(train, prefix)
        for prefix in INSEASON_SPECS
    }
    career_tables = build_career_cumulative_tables(train, target_season=2025)
    career_lookups = build_next_season_career_lookups(
        career_tables,
        target_season=2025,
        global_priors=global_priors,
        smoothing=SMOOTHING,
    )
    features = add_inseason_features(
        train,
        training_priors,
        global_priors,
        smoothing=SMOOTHING,
        join_on_season=True,
    )
    features = add_career_profile_features(
        features,
        career_tables,
        global_priors,
        smoothing=SMOOTHING,
    )
    features = add_v9_context_features(features)
    feature_columns = [
        *base_feature_columns,
        *CONTEXT_FEATURE_COLUMNS,
        *INSEASON_FEATURE_COLUMNS,
    ]
    bplus_feature_columns = [*feature_columns, *CAREER_PROFILE_FEATURE_COLUMNS]
    return (
        features,
        feature_columns,
        bplus_feature_columns,
        global_priors,
        final_priors,
        career_lookups,
    )


# 두 seed 전체 재학습과 제출 모델 저장
def train_final_models(train, base_feature_columns, result):
    """양의 가중치를 받은 피처·seed CatBoost를 전체 데이터에서 재학습한다."""
    if result.get("mode") != "full":
        raise ValueError("최종 학습에는 full 검증 결과가 필요합니다.")
    (
        features,
        feature_columns,
        bplus_feature_columns,
        global_priors,
        final_priors,
        career_lookups,
    ) = build_final_training_features(train, base_feature_columns)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for stale_model in MODEL_DIR.glob("*.cbm"):
        stale_model.unlink()
    model_specs = {
        "v9_seed_1": {
            "seed": 1,
            "feature_columns": feature_columns,
            "filename": "catboost_v9_seed_1.cbm",
        },
        "bplus_seed_1": {
            "seed": 1,
            "feature_columns": bplus_feature_columns,
            "filename": "catboost_bplus_seed_1.cbm",
        },
        "bplus_seed_2": {
            "seed": 2,
            "feature_columns": bplus_feature_columns,
            "filename": "catboost_bplus_seed_2.cbm",
        },
    }
    selected_model_specs = []
    latest_mask = features["season"] == features["season"].max()
    latest_weighted_probability = np.zeros(int(latest_mask.sum()), dtype=float)
    for name, weight in result["ensemble_weights"].items():
        if float(weight) <= 1e-8:
            continue
        spec = model_specs[name]
        model = make_v9_catboost(spec["seed"], FULL_ITERATIONS, verbose=100)
        started_at = perf_counter()
        model.fit(
            features.loc[:, spec["feature_columns"]],
            features[TARGET_COL],
            cat_features=[
                column
                for column in V9_CATEGORICAL_COLUMNS
                if column in spec["feature_columns"]
            ],
        )
        model.save_model(str(MODEL_DIR / spec["filename"]))
        latest_probability = positive_class_probability(
            model,
            features.loc[latest_mask, spec["feature_columns"]],
        )
        latest_weighted_probability += float(weight) * latest_probability
        selected_model_specs.append(
            {
                "name": name,
                "filename": spec["filename"],
                "feature_columns": spec["feature_columns"],
                "weight": float(weight),
                "seed": spec["seed"],
            }
        )
        print(
            f"{name} 전체 모델 저장: {perf_counter() - started_at:.1f}초",
            flush=True,
        )

    # 2025 시즌 시작 prior 표 저장
    for prefix, prior_table in final_priors.items():
        prior_table.to_csv(
            MODEL_DIR / f"prior_{prefix}.csv",
            index=False,
            encoding="utf-8",
        )
    for prefix, career_lookup in career_lookups.items():
        career_lookup.to_csv(
            MODEL_DIR / f"career_{prefix}.csv",
            index=False,
            encoding="utf-8",
        )
    target_result = estimate_robust_target_rate(train, target_year=2025)
    anchor_mean = float(latest_weighted_probability.mean())
    capped_target = min(
        anchor_mean,
        max(target_result["target_rate"], anchor_mean - 0.08),
    )
    offset = (
        find_logit_offset_for_mean(latest_weighted_probability, capped_target)
        if capped_target < anchor_mean - 1e-9
        else 0.0
    )
    calibration = {
        "target_2025": target_result["target_rate"],
        "target_mode": target_result["mode"],
        "anchor_season": int(train["season"].max()),
        "anchor_mean": anchor_mean,
        "capped_target": capped_target,
        "offset": offset,
    }
    del features
    gc.collect()
    return feature_columns, global_priors, selected_model_specs, calibration


# 추론 메타데이터와 DACON 코드 제출 ZIP 생성
def build_submission_package(result, feature_columns, global_priors, model_specs, calibration):
    """학습·피처·보정 설정을 저장하고 공식 최상위 구조로 압축한다."""
    metadata = {
        "feature_columns": feature_columns,
        "categorical_columns": V9_CATEGORICAL_COLUMNS,
        "models": model_specs,
        "iterations": FULL_ITERATIONS,
        "smoothing": SMOOTHING,
        "inseason_specs": INSEASON_SPECS,
        "global_priors": global_priors,
        **calibration,
    }
    with (MODEL_DIR / "metadata.json").open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE_DIR.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(PACKAGE_DIR))
    print(f"이슈 17 제출 ZIP 생성: {ZIP_PATH}", flush=True)


# 검증·전체 학습·제출 생성 단계 실행
def main():
    """선택한 실행 단계에 따라 v9 검증과 최종 제출 생성을 수행한다."""
    args = parse_args()
    data_dir = find_data_dir(PROJECT_ROOT)
    train, test, _ = load_competition_data(data_dir)
    base_feature_columns = [column for column in test.columns if column != ID_COL]
    if len(base_feature_columns) != 47:
        raise ValueError(f"원본 입력 피처 수는 47개여야 합니다: {len(base_feature_columns)}")

    if args.stage in {"validate", "all"}:
        result = run_validation(
            train,
            base_feature_columns,
            args.mode,
            args.include_ablation,
        )
    else:
        if not RESULT_PATH.exists():
            raise FileNotFoundError("먼저 full 검증 결과를 생성해야 합니다.")
        result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))

    if args.stage in {"final", "all"}:
        feature_columns, global_priors, model_specs, calibration = train_final_models(
            train,
            base_feature_columns,
            result,
        )
        build_submission_package(
            result,
            feature_columns,
            global_priors,
            model_specs,
            calibration,
        )


if __name__ == "__main__":
    main()
