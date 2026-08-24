"""최근 시즌 일반화를 기준으로 CatBoost 후보를 비교하고 제출 모델을 저장하는 실행 스크립트."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


# 프로젝트 공통 모듈 검색 경로 등록
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import (  # noqa: E402
    make_recency_weights,
    shrink_probabilities,
    weighted_season_score,
)
from src.utils import (  # noqa: E402
    ID_COL,
    TARGET_COL,
    evaluate_predictions,
    find_data_dir,
    load_competition_data,
    save_submission,
    set_seed,
)


# 실험 재현과 최근 시즌 비교 조건 설정
SEED = 42
VALID_SEASONS = (2023, 2024)
RECENT_SCORE_WEIGHTS = {2023: 0.3, 2024: 0.7}
RECENCY_DECAY = 0.75
RECENCY_MINIMUM = 0.25
set_seed(SEED)

# 원본 데이터에서 범주형 의미를 갖는 컬럼 설정
BASE_CATEGORICAL_COLUMNS = [
    "season",
    "game_month",
    "game_dayofweek",
    "inning",
    "top_bottom",
    "game_type",
    "balls_before",
    "strikes_before",
    "outs_before",
    "runner_on_1b",
    "runner_on_2b",
    "runner_on_3b",
    "num_runners_on",
    "base_state",
    "pitcher_id",
    "batter_id",
    "pitcher_hand",
    "batter_hand",
    "pitcher_team_id",
    "batter_team_id",
]

# 실험 결과와 개선 제출 패키지 경로 설정
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMAGES_DIR = PROJECT_ROOT / "docs" / "images"
SUBMISSION_DIR = PROJECT_ROOT / "submissions" / "improved_catboost_code"
RESULTS_PATH = OUTPUTS_DIR / "issue4_improvement_results_v2.csv"
SUMMARY_PATH = OUTPUTS_DIR / "issue4_improvement_summary_v2.csv"
CALIBRATION_PATH = OUTPUTS_DIR / "issue4_improvement_calibration_v2.csv"
BEST_CONFIG_PATH = OUTPUTS_DIR / "issue4_best_config.json"
LOCAL_SUBMISSION_PATH = PROJECT_ROOT / "submissions" / "submission_issue4_improved.csv"
MODEL_PATH = SUBMISSION_DIR / "model" / "improved_catboost.cbm"
METADATA_PATH = SUBMISSION_DIR / "model" / "metadata.json"
GRAPH_PATH = IMAGES_DIR / "issue4_recent_generalization.png"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# 비교 후보 설정 생성
def make_candidate(
    name,
    iterations,
    depth=7,
    l2_leaf_reg=3.0,
    recency_weighted=False,
    drop_columns=(),
    training_start_season=None,
):
    """최근 시즌 실험 한 건의 재현 가능한 설정을 반환한다."""
    return {
        "name": name,
        "iterations": int(iterations),
        "depth": int(depth),
        "l2_leaf_reg": float(l2_leaf_reg),
        "recency_weighted": bool(recency_weighted),
        "drop_columns": tuple(drop_columns),
        "training_start_season": training_start_season,
    }


# 후보 설정에 맞는 CatBoost 모델 생성
def make_model(candidate, verbose=False):
    """후보별 반복 수와 깊이를 적용한 규제 CatBoost 모델을 반환한다."""
    return CatBoostClassifier(
        iterations=candidate["iterations"],
        learning_rate=0.03,
        depth=candidate["depth"],
        l2_leaf_reg=candidate["l2_leaf_reg"],
        random_strength=1.0,
        loss_function="Logloss",
        eval_metric="BrierScore",
        random_seed=SEED,
        allow_writing_files=False,
        thread_count=-1,
        verbose=verbose,
    )


# 학습 시점 이전 데이터만 사용하는 후보별 입력 생성
def make_fold_data(train, candidate, valid_season):
    """후보의 시작 시즌과 제외 피처를 반영한 학습·검증 입력을 반환한다."""
    train_mask = train["season"] < valid_season
    start_season = candidate["training_start_season"]
    if start_season is not None:
        train_mask &= train["season"] >= start_season
    valid_mask = train["season"] == valid_season

    train_part = train.loc[train_mask]
    valid_part = train.loc[valid_mask]
    feature_columns = [
        column
        for column in train.columns
        if column not in {ID_COL, TARGET_COL, *candidate["drop_columns"]}
    ]
    categorical_columns = [
        column
        for column in BASE_CATEGORICAL_COLUMNS
        if column in feature_columns
    ]

    if train_part.empty or valid_part.empty:
        raise ValueError(f"{valid_season} 시즌의 학습 또는 검증 데이터가 비어 있습니다.")

    return {
        "X_train": train_part.loc[:, feature_columns],
        "y_train": train_part[TARGET_COL],
        "train_seasons": train_part["season"],
        "X_valid": valid_part.loc[:, feature_columns],
        "y_valid": valid_part[TARGET_COL],
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
    }


# 완료 후보의 시즌 결과 존재 여부 확인
def candidate_is_complete(existing_results, candidate_name):
    """결과 CSV에 최근 검증 시즌 두 개가 모두 있으면 참을 반환한다."""
    if existing_results.empty:
        return False
    seasons = set(
        existing_results.loc[
            existing_results["candidate"] == candidate_name,
            "valid_season",
        ].astype(int)
    )
    return seasons == set(VALID_SEASONS)


# 단일 후보의 2023·2024 고정 반복 수 평가
def evaluate_candidate(
    train,
    candidate,
    result_rows,
    prediction_cache,
    persist_results=True,
):
    """후보를 두 최근 시즌에서 평가하고 행별 결과와 예측을 저장한다."""
    print(f"\n후보 평가 시작: {candidate['name']}", flush=True)
    for valid_season in VALID_SEASONS:
        fold = make_fold_data(train, candidate, valid_season)
        sample_weight = None
        if candidate["recency_weighted"]:
            sample_weight = make_recency_weights(
                fold["train_seasons"],
                decay=RECENCY_DECAY,
                minimum=RECENCY_MINIMUM,
            )

        model = make_model(candidate)
        fit_start = perf_counter()
        model.fit(
            fold["X_train"],
            fold["y_train"],
            cat_features=fold["categorical_columns"],
            sample_weight=sample_weight,
        )
        training_seconds = perf_counter() - fit_start
        probability = model.predict_proba(fold["X_valid"])[:, 1]
        scores = evaluate_predictions(fold["y_valid"], probability)
        base_probability = float(
            np.average(fold["y_train"], weights=sample_weight)
            if sample_weight is not None
            else fold["y_train"].mean()
        )

        result_rows.append(
            {
                "candidate": candidate["name"],
                "valid_season": valid_season,
                "brier": scores["brier"],
                "bss": scores["bss"],
                "log_loss": scores["log_loss"],
                "roc_auc": scores["roc_auc"],
                "prediction_mean": float(probability.mean()),
                "prediction_std": float(probability.std()),
                "base_probability": base_probability,
                "train_rows": len(fold["X_train"]),
                "feature_count": len(fold["feature_columns"]),
                "iterations": candidate["iterations"],
                "depth": candidate["depth"],
                "l2_leaf_reg": candidate["l2_leaf_reg"],
                "recency_weighted": candidate["recency_weighted"],
                "drop_columns": "+".join(candidate["drop_columns"]) or "none",
                "training_start_season": candidate["training_start_season"],
                "training_seconds": training_seconds,
            }
        )
        prediction_cache[(candidate["name"], valid_season)] = {
            "y_true": fold["y_valid"].to_numpy(),
            "probability": probability,
            "base_probability": base_probability,
        }
        if persist_results:
            pd.DataFrame(result_rows).to_csv(
                RESULTS_PATH,
                index=False,
                encoding="utf-8-sig",
            )
        print(
            f"{valid_season}: BSS={scores['bss']:.2f}, "
            f"Brier={scores['brier']:.6f}, "
            f"AUC={scores['roc_auc']:.6f}, "
            f"시간={training_seconds:.1f}초",
            flush=True,
        )
        del model, fold, sample_weight, probability
        gc.collect()


# 후보별 최근 가중 점수 요약 생성
def summarize_candidates(results):
    """후보별 2023·2024 결과와 최근 가중 지표를 한 행으로 집계한다."""
    summary_rows = []
    for candidate_name, group in results.groupby("candidate", sort=False):
        indexed = group.set_index("valid_season")
        if not set(VALID_SEASONS).issubset(indexed.index):
            continue
        bss_by_season = {
            season: float(indexed.loc[season, "bss"])
            for season in VALID_SEASONS
        }
        brier_by_season = {
            season: float(indexed.loc[season, "brier"])
            for season in VALID_SEASONS
        }
        auc_by_season = {
            season: float(indexed.loc[season, "roc_auc"])
            for season in VALID_SEASONS
        }
        first = group.iloc[0]
        summary_rows.append(
            {
                "candidate": candidate_name,
                "bss_2023": bss_by_season[2023],
                "bss_2024": bss_by_season[2024],
                "recent_weighted_bss": weighted_season_score(
                    bss_by_season,
                    RECENT_SCORE_WEIGHTS,
                ),
                "recent_weighted_brier": weighted_season_score(
                    brier_by_season,
                    RECENT_SCORE_WEIGHTS,
                ),
                "auc_2023": auc_by_season[2023],
                "auc_2024": auc_by_season[2024],
                "recent_weighted_auc": weighted_season_score(
                    auc_by_season,
                    RECENT_SCORE_WEIGHTS,
                ),
                "worst_bss": min(bss_by_season.values()),
                "iterations": int(first["iterations"]),
                "depth": int(first["depth"]),
                "l2_leaf_reg": float(first["l2_leaf_reg"]),
                "recency_weighted": bool(first["recency_weighted"]),
                "drop_columns": first["drop_columns"],
                "training_start_season": first["training_start_season"],
            }
        )
    return pd.DataFrame(summary_rows).sort_values(
        ["recent_weighted_auc", "recent_weighted_brier"],
        ascending=[False, True],
    )


# 선택 후보의 확률 축소 alpha 비교
def evaluate_calibration(selected_candidate, prediction_cache):
    """선택 후보를 기준 확률 방향으로 축소하고 최근 가중 점수를 비교한다."""
    rows = []
    for alpha in (0.25, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 1.00):
        season_scores = {}
        season_briers = {}
        for valid_season in VALID_SEASONS:
            cached = prediction_cache[(selected_candidate["name"], valid_season)]
            calibrated = shrink_probabilities(
                cached["probability"],
                cached["base_probability"],
                alpha,
            )
            scores = evaluate_predictions(cached["y_true"], calibrated)
            season_scores[valid_season] = scores["bss"]
            season_briers[valid_season] = scores["brier"]
        rows.append(
            {
                "alpha": alpha,
                "bss_2023": season_scores[2023],
                "bss_2024": season_scores[2024],
                "recent_weighted_bss": weighted_season_score(
                    season_scores,
                    RECENT_SCORE_WEIGHTS,
                ),
                "recent_weighted_brier": weighted_season_score(
                    season_briers,
                    RECENT_SCORE_WEIGHTS,
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["recent_weighted_brier", "recent_weighted_bss"],
        ascending=[True, False],
    )


# 선택 후보의 최근 시즌 비교 그래프 저장
def save_result_graph(summary, calibration):
    """상위 후보의 시즌별 BSS와 alpha별 보정 성능을 하나의 이미지로 저장한다."""
    top = summary.head(10).sort_values("recent_weighted_auc")
    figure, axes = plt.subplots(1, 2, figsize=(18, 7))

    y_positions = np.arange(len(top))
    axes[0].barh(
        y_positions - 0.18,
        top["bss_2023"],
        height=0.36,
        color="royalblue",
        label="2023 BSS",
    )
    axes[0].barh(
        y_positions + 0.18,
        top["bss_2024"],
        height=0.36,
        color="seagreen",
        label="2024 BSS",
    )
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(top["candidate"])
    axes[0].set_title("Recent-season BSS by Candidate")
    axes[0].set_xlabel("BSS (higher is better)")
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend()

    calibration_plot = calibration.sort_values("alpha")
    axes[1].plot(
        calibration_plot["alpha"],
        calibration_plot["recent_weighted_brier"],
        marker="o",
        linewidth=3,
        color="darkorange",
        label="30% 2023 + 70% 2024 Brier",
    )
    selected_row = calibration.loc[calibration["recent_weighted_brier"].idxmin()]
    axes[1].scatter(
        [selected_row["alpha"]],
        [selected_row["recent_weighted_brier"]],
        color="crimson",
        s=110,
        zorder=4,
        label=f"Selected alpha={selected_row['alpha']:.2f}",
    )
    axes[1].set_title("Probability Shrinkage — Recent Weighted Brier")
    axes[1].set_xlabel("alpha (1.0 = original model)")
    axes[1].set_ylabel("Weighted Brier Score (lower is better)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.suptitle("Issue 4 Recent-season Generalization Improvements")
    plt.tight_layout()
    figure.savefig(GRAPH_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


# 전체 데이터 재학습과 개선 모델·메타데이터 저장
def train_final_model(train, test, sample_submission, candidate, alpha):
    """선택 설정으로 전체 학습하고 모델·보정 정보·로컬 제출을 저장한다."""
    start_season = candidate["training_start_season"]
    train_mask = pd.Series(True, index=train.index)
    if start_season is not None:
        train_mask &= train["season"] >= start_season
    final_train = train.loc[train_mask]
    feature_columns = [
        column
        for column in train.columns
        if column not in {ID_COL, TARGET_COL, *candidate["drop_columns"]}
    ]
    categorical_columns = [
        column for column in BASE_CATEGORICAL_COLUMNS if column in feature_columns
    ]
    sample_weight = None
    if candidate["recency_weighted"]:
        sample_weight = make_recency_weights(
            final_train["season"],
            decay=RECENCY_DECAY,
            minimum=RECENCY_MINIMUM,
        )

    model = make_model(candidate, verbose=25)
    model.fit(
        final_train.loc[:, feature_columns],
        final_train[TARGET_COL],
        cat_features=categorical_columns,
        sample_weight=sample_weight,
    )
    model.save_model(MODEL_PATH)

    base_probability = float(
        np.average(
            final_train[TARGET_COL],
            weights=sample_weight,
        )
        if sample_weight is not None
        else final_train[TARGET_COL].mean()
    )
    raw_probability = model.predict_proba(test.loc[:, feature_columns])[:, 1]
    final_probability = shrink_probabilities(
        raw_probability,
        base_probability,
        alpha,
    )
    submission = sample_submission.copy()
    submission[TARGET_COL] = final_probability
    save_submission(submission, test, LOCAL_SUBMISSION_PATH)

    metadata = {
        "candidate": candidate["name"],
        "iterations": candidate["iterations"],
        "depth": candidate["depth"],
        "l2_leaf_reg": candidate["l2_leaf_reg"],
        "recency_weighted": candidate["recency_weighted"],
        "recency_decay": RECENCY_DECAY,
        "recency_minimum": RECENCY_MINIMUM,
        "training_start_season": candidate["training_start_season"],
        "drop_columns": list(candidate["drop_columns"]),
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "alpha": float(alpha),
        "base_probability": base_probability,
        "seed": SEED,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    BEST_CONFIG_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata, submission


# 개선 후보 순차 실행과 최종 선택
def main():
    """최근 시즌 후보 평가부터 전체 학습과 그래프 저장까지 실행한다."""
    data_dir = find_data_dir(PROJECT_ROOT)
    train, test, sample_submission = load_competition_data(data_dir)
    existing_results = (
        pd.read_csv(RESULTS_PATH, encoding="utf-8-sig")
        if RESULTS_PATH.exists()
        else pd.DataFrame()
    )
    result_rows = existing_results.to_dict("records")
    prediction_cache = {}

    # 1단계 고정 반복 수 비교 후보
    iteration_candidates = [
        make_candidate(f"raw_iter_{iterations}", iterations)
        for iterations in (4, 10, 25, 50, 97)
    ]
    for candidate in iteration_candidates:
        if not candidate_is_complete(existing_results, candidate["name"]):
            evaluate_candidate(train, candidate, result_rows, prediction_cache)

    results = pd.DataFrame(result_rows)
    iteration_names = {candidate["name"] for candidate in iteration_candidates}
    summary = summarize_candidates(
        results.loc[results["candidate"].isin(iteration_names)]
    )
    best_iteration = int(summary.iloc[0]["iterations"])
    print(f"\n최근 시즌 최적 반복 수: {best_iteration}", flush=True)

    # 2단계 최근 가중치·피처 제거·학습 구간 비교 후보
    structural_candidates = [
        make_candidate(
            f"recency_weighted_iter_{best_iteration}",
            best_iteration,
            recency_weighted=True,
        ),
        make_candidate(
            f"recency_no_season_iter_{best_iteration}",
            best_iteration,
            recency_weighted=True,
            drop_columns=("season",),
        ),
        make_candidate(
            f"recency_no_player_ids_iter_{best_iteration}",
            best_iteration,
            recency_weighted=True,
            drop_columns=("pitcher_id", "batter_id"),
        ),
        make_candidate(
            f"recency_no_season_or_player_ids_iter_{best_iteration}",
            best_iteration,
            recency_weighted=True,
            drop_columns=("season", "pitcher_id", "batter_id"),
        ),
        make_candidate(
            f"recent_2021_weighted_iter_{best_iteration}",
            best_iteration,
            recency_weighted=True,
            training_start_season=2021,
        ),
    ]
    for candidate in structural_candidates:
        current_results = pd.DataFrame(result_rows)
        if not candidate_is_complete(current_results, candidate["name"]):
            evaluate_candidate(train, candidate, result_rows, prediction_cache)

    # 3단계 보수적인 트리 깊이 비교 후보
    regularized_candidates = [
        make_candidate(
            f"recency_depth_{depth}_iter_{best_iteration}",
            best_iteration,
            depth=depth,
            l2_leaf_reg=10.0,
            recency_weighted=True,
        )
        for depth in (4, 5, 6)
    ]
    for candidate in regularized_candidates:
        current_results = pd.DataFrame(result_rows)
        if not candidate_is_complete(current_results, candidate["name"]):
            evaluate_candidate(train, candidate, result_rows, prediction_cache)

    all_candidates = {
        candidate["name"]: candidate
        for candidate in (
            iteration_candidates + structural_candidates + regularized_candidates
        )
    }
    results = pd.DataFrame(result_rows)
    results = results.loc[results["candidate"].isin(all_candidates)]
    summary = summarize_candidates(results)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print("\n최근 시즌 후보 순위", flush=True)
    print(summary.head(12).to_string(index=False), flush=True)

    # 최종 선택 후보의 설정 탐색
    selected_name = str(summary.iloc[0]["candidate"])
    selected_candidate = all_candidates[selected_name]

    # 캐시 재실행 상황에서 선택 후보 예측 배열 복원
    missing_prediction = any(
        (selected_name, season) not in prediction_cache
        for season in VALID_SEASONS
    )
    if missing_prediction:
        temporary_rows = []
        evaluate_candidate(
            train,
            selected_candidate,
            temporary_rows,
            prediction_cache,
            persist_results=False,
        )

    calibration = evaluate_calibration(selected_candidate, prediction_cache)
    calibration.to_csv(CALIBRATION_PATH, index=False, encoding="utf-8-sig")
    selected_alpha = float(calibration.iloc[0]["alpha"])
    print("\n확률 축소 비교", flush=True)
    print(calibration.to_string(index=False), flush=True)
    print(
        f"\n최종 후보: {selected_name}, alpha={selected_alpha}",
        flush=True,
    )

    save_result_graph(summary, calibration)
    metadata, submission = train_final_model(
        train,
        test,
        sample_submission,
        selected_candidate,
        selected_alpha,
    )
    print(f"최종 설정 저장: {BEST_CONFIG_PATH}", flush=True)
    print(f"최종 모델 저장: {MODEL_PATH}", flush=True)
    print(f"비교 그래프 저장: {GRAPH_PATH}", flush=True)
    print(f"로컬 제출 저장: {LOCAL_SUBMISSION_PATH}", flush=True)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    print(submission.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
