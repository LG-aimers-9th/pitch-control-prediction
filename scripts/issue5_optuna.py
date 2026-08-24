"""시간 Fold로 CatBoost와 LightGBM을 안전하게 최적화하는 이슈 5 실행 스크립트."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
import sys

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import mean_squared_error


# 프로젝트 공통 모듈 검색 경로 등록
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import (  # noqa: E402
    encode_categories_from_training,
    make_config_fingerprint,
    make_recency_weights,
    make_temporal_folds,
    summarize_tuning_briers,
)
from src.utils import (  # noqa: E402
    ID_COL,
    TARGET_COL,
    find_data_dir,
    load_competition_data,
    set_seed,
)


# 모든 모델이 공유하는 재현·시간 검증 설정
SEED = 42
VALID_SEASONS = (2021, 2022, 2023)
RECENCY_DECAY = 0.75
RECENCY_MINIMUM = 0.25
EARLY_STOPPING_ROUNDS = 50
set_seed(SEED)

# 이슈 4에서 선택한 입력 구조와 이슈 5 산출물 경로
ISSUE4_METADATA_PATH = (
    PROJECT_ROOT
    / "submissions"
    / "improved_catboost_code"
    / "model"
    / "metadata.json"
)
OPTUNA_DIR = PROJECT_ROOT / "outputs" / "optuna"
IMAGE_DIR = PROJECT_ROOT / "docs" / "images"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "issue5_trial_summary.csv"

# 실행 규모별 trial 수와 시즌당 최대 표본 수
MODE_SETTINGS = {
    "smoke": {"trials": 3, "max_rows_per_season": 5000},
    "quick": {"trials": 30, "max_rows_per_season": 50000},
    "full": {"trials": 100, "max_rows_per_season": None},
}


# 실행 인자 정의
def parse_args():
    """실험 규모, 대상 모델과 CPU 스레드 수를 명령행에서 읽는다."""
    parser = argparse.ArgumentParser(
        description="이슈 5 시간 기반 Optuna 최적화 실행",
    )
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_SETTINGS),
        default="smoke",
        help="smoke=3회 소표본, quick=30회 중간 표본, full=100회 전체 데이터",
    )
    parser.add_argument(
        "--model",
        choices=("catboost", "lightgbm", "both"),
        default="both",
        help="최적화할 모델",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="개별 모델이 사용할 CPU 스레드 수",
    )
    return parser.parse_args()


# 잘못된 실행 인자 조기 차단
def validate_run_settings(mode, model_name, threads):
    """지원 실행 모드·모델과 양의 스레드 수를 검사한다."""
    if mode not in MODE_SETTINGS:
        raise ValueError(f"지원하지 않는 실행 모드입니다: {mode}")
    if model_name not in {"catboost", "lightgbm", "both"}:
        raise ValueError(f"지원하지 않는 모델입니다: {model_name}")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads는 1 이상의 정수여야 합니다.")
    return True


# 이슈 4에서 고정한 피처·범주형 컬럼 설정 로딩
def load_issue4_feature_policy(metadata_path=ISSUE4_METADATA_PATH):
    """이슈 4 메타데이터에서 튜닝 중 바꾸지 않을 입력 정책을 읽는다."""
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"이슈 4 메타데이터가 없습니다: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    feature_columns = metadata.get("feature_columns")
    categorical_columns = metadata.get("categorical_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("이슈 4 feature_columns 설정이 올바르지 않습니다.")
    if not isinstance(categorical_columns, list):
        raise ValueError("이슈 4 categorical_columns 설정이 올바르지 않습니다.")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("이슈 4 feature_columns에 중복 값이 있습니다.")
    if not set(categorical_columns).issubset(feature_columns):
        raise ValueError("범주형 컬럼은 모두 feature_columns에 포함되어야 합니다.")
    return feature_columns, categorical_columns


# 스모크·빠른 실험용 시즌별 동일 상한 표본 생성
def sample_seasons_for_mode(train, max_rows_per_season, seed=SEED):
    """각 시즌을 같은 최대 행 수로 재현 가능하게 표본 추출하고 시간순으로 정렬한다."""
    if max_rows_per_season is None:
        return train.reset_index(drop=True).copy()
    if isinstance(max_rows_per_season, bool) or max_rows_per_season < 1:
        raise ValueError("시즌당 최대 행 수는 1 이상의 정수여야 합니다.")
    sampled = []
    for season, group in train.groupby("season", sort=True):
        sample_size = min(len(group), max_rows_per_season)
        sampled.append(group.sample(n=sample_size, random_state=seed + int(season)))
    return (
        pd.concat(sampled, ignore_index=False)
        .sort_values(["season", ID_COL])
        .reset_index(drop=True)
    )


# Optuna study와 실제 입력 조건의 일치 여부 확인
def prepare_study(model_name, mode, experiment_config):
    """SQLite study를 생성·재개하고 기존 설정의 지문이 같은지 검사한다."""
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    database_path = OPTUNA_DIR / f"{model_name}_{mode}_study.db"
    study_name = f"issue5_{model_name}_{mode}"
    storage = f"sqlite:///{database_path.resolve()}"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=2,
            n_warmup_steps=1,
        ),
        load_if_exists=True,
    )
    fingerprint = make_config_fingerprint(experiment_config)
    saved_fingerprint = study.user_attrs.get("config_fingerprint")
    if saved_fingerprint is not None and saved_fingerprint != fingerprint:
        raise ValueError(
            "기존 study와 현재 데이터·피처·검증 설정이 다릅니다. "
            "다른 study 이름을 사용해야 합니다."
        )
    if saved_fingerprint is None:
        study.set_user_attr("config_fingerprint", fingerprint)
        study.set_user_attr("experiment_config", experiment_config)
    return study, database_path


# CatBoost trial별 탐색 파라미터 생성
def suggest_catboost_params(trial, mode):
    """실행 규모에 맞는 CatBoost 하이퍼파라미터를 반환한다."""
    iteration_high = 300 if mode == "smoke" else 2000
    iteration_low = 80 if mode == "smoke" else 300
    return {
        "iterations": trial.suggest_int("iterations", iteration_low, iteration_high),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 3.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
        "border_count": trial.suggest_int("border_count", 64, 255),
    }


# LightGBM trial별 탐색 파라미터 생성
def suggest_lightgbm_params(trial, mode):
    """실행 규모에 맞는 LightGBM 하이퍼파라미터를 반환한다."""
    estimator_high = 300 if mode == "smoke" else 2000
    estimator_low = 80 if mode == "smoke" else 300
    return {
        "n_estimators": trial.suggest_int("n_estimators", estimator_low, estimator_high),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 30.0, log=True),
    }


# 공통 시간 Fold 입력과 최근 시즌 가중치 생성
def make_fold_payload(train, train_index, valid_index, feature_columns):
    """한 Fold의 입력·정답·최근 시즌 학습 가중치를 같은 행 순서로 반환한다."""
    train_part = train.iloc[train_index]
    valid_part = train.iloc[valid_index]
    X_train = train_part.loc[:, feature_columns].copy()
    X_valid = valid_part.loc[:, feature_columns].copy()
    y_train = train_part[TARGET_COL].to_numpy(dtype="int8")
    y_valid = valid_part[TARGET_COL].to_numpy(dtype="int8")
    sample_weight = make_recency_weights(
        train_part["season"].to_numpy(),
        decay=RECENCY_DECAY,
        minimum=RECENCY_MINIMUM,
    )
    return X_train, y_train, X_valid, y_valid, sample_weight


# CatBoost 시간 Fold objective 생성
def make_catboost_objective(train, folds, feature_columns, categorical_columns, mode, threads):
    """각 trial을 세 시간 Fold에서 평가하는 CatBoost objective를 반환한다."""
    def objective(trial):
        params = suggest_catboost_params(trial, mode)
        fold_briers = []
        fold_best_iterations = []
        started_at = perf_counter()
        for fold_number, (train_index, valid_index) in enumerate(folds, start=1):
            X_train, y_train, X_valid, y_valid, sample_weight = make_fold_payload(
                train,
                train_index,
                valid_index,
                feature_columns,
            )
            model = CatBoostClassifier(
                **params,
                loss_function="Logloss",
                eval_metric="BrierScore",
                random_seed=SEED,
                allow_writing_files=False,
                thread_count=threads,
                verbose=False,
            )
            model.fit(
                X_train,
                y_train,
                cat_features=categorical_columns,
                sample_weight=sample_weight,
                eval_set=(X_valid, y_valid),
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                verbose=False,
            )
            probability = model.predict_proba(X_valid)[:, 1]
            brier = float(mean_squared_error(y_valid, probability))
            fold_briers.append(brier)
            fold_best_iterations.append(int(model.get_best_iteration()))
            trial.set_user_attr(f"fold_{fold_number}_brier", brier)
            trial.set_user_attr(
                f"fold_{fold_number}_valid_season",
                int(train.iloc[valid_index]["season"].iloc[0]),
            )
            trial.report(float(np.mean(fold_briers)), step=fold_number)
            del model, X_train, X_valid, y_train, y_valid, sample_weight, probability
            gc.collect()
            if trial.should_prune():
                raise optuna.TrialPruned()

        summary = summarize_tuning_briers(fold_briers)
        trial.set_user_attr("fold_brier_std", summary["std"])
        trial.set_user_attr("worst_fold_brier", summary["worst"])
        trial.set_user_attr("best_iterations", fold_best_iterations)
        trial.set_user_attr("training_seconds", perf_counter() - started_at)
        return summary["mean"]

    return objective


# LightGBM 시간 Fold objective 생성
def make_lightgbm_objective(train, folds, feature_columns, categorical_columns, mode, threads):
    """Fold별 학습 기준 범주 변환을 포함한 LightGBM objective를 반환한다."""
    def objective(trial):
        params = suggest_lightgbm_params(trial, mode)
        fold_briers = []
        fold_best_iterations = []
        started_at = perf_counter()
        for fold_number, (train_index, valid_index) in enumerate(folds, start=1):
            X_train, y_train, X_valid, y_valid, sample_weight = make_fold_payload(
                train,
                train_index,
                valid_index,
                feature_columns,
            )
            X_train, X_valid = encode_categories_from_training(
                X_train,
                X_valid,
                categorical_columns,
            )
            model = lgb.LGBMClassifier(
                **params,
                objective="binary",
                random_state=SEED,
                n_jobs=threads,
                verbosity=-1,
                subsample_freq=1,
            )
            model.fit(
                X_train,
                y_train,
                sample_weight=sample_weight,
                eval_set=[(X_valid, y_valid)],
                eval_metric="binary_logloss",
                categorical_feature=list(categorical_columns),
                callbacks=[
                    lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            probability = model.predict_proba(
                X_valid,
                num_iteration=model.best_iteration_,
            )[:, 1]
            brier = float(mean_squared_error(y_valid, probability))
            fold_briers.append(brier)
            fold_best_iterations.append(int(model.best_iteration_ or params["n_estimators"]))
            trial.set_user_attr(f"fold_{fold_number}_brier", brier)
            trial.set_user_attr(
                f"fold_{fold_number}_valid_season",
                int(train.iloc[valid_index]["season"].iloc[0]),
            )
            trial.report(float(np.mean(fold_briers)), step=fold_number)
            del model, X_train, X_valid, y_train, y_valid, sample_weight, probability
            gc.collect()
            if trial.should_prune():
                raise optuna.TrialPruned()

        summary = summarize_tuning_briers(fold_briers)
        trial.set_user_attr("fold_brier_std", summary["std"])
        trial.set_user_attr("worst_fold_brier", summary["worst"])
        trial.set_user_attr("best_iterations", fold_best_iterations)
        trial.set_user_attr("training_seconds", perf_counter() - started_at)
        return summary["mean"]

    return objective


# 완료 trial의 비교 가능한 표 변환
def study_to_frame(study, model_name, mode):
    """완료된 trial의 평균·Fold·안정성·파라미터를 한 행씩 반환한다."""
    rows = []
    for trial in study.get_trials(
        deepcopy=False,
        states=(optuna.trial.TrialState.COMPLETE,),
    ):
        row = {
            "model": model_name,
            "mode": mode,
            "trial": trial.number,
            "mean_brier": float(trial.value),
            "fold_brier_std": trial.user_attrs.get("fold_brier_std"),
            "worst_fold_brier": trial.user_attrs.get("worst_fold_brier"),
            "training_seconds": trial.user_attrs.get("training_seconds"),
            "parameters": json.dumps(trial.params, sort_keys=True),
        }
        for fold_number in range(1, len(VALID_SEASONS) + 1):
            row[f"fold_{fold_number}_brier"] = trial.user_attrs.get(
                f"fold_{fold_number}_brier"
            )
        rows.append(row)
    return pd.DataFrame(rows)


# 최적 trial 설정과 실행 조건 JSON 저장
def save_best_result(study, model_name, mode, database_path, experiment_config):
    """후속 재학습에서 사용할 최적 파라미터와 검증 정보를 JSON으로 저장한다."""
    if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        raise ValueError(f"완료된 {model_name} trial이 없습니다.")
    best = study.best_trial
    result = {
        "model": model_name,
        "mode": mode,
        "study_name": study.study_name,
        "database_path": str(database_path.relative_to(PROJECT_ROOT)),
        "trial_number": best.number,
        "mean_brier": float(best.value),
        "fold_brier_std": best.user_attrs.get("fold_brier_std"),
        "worst_fold_brier": best.user_attrs.get("worst_fold_brier"),
        "fold_briers": [
            best.user_attrs.get(f"fold_{fold_number}_brier")
            for fold_number in range(1, len(VALID_SEASONS) + 1)
        ],
        "best_iterations": best.user_attrs.get("best_iterations"),
        "parameters": best.params,
        "experiment_config": experiment_config,
    }
    output_path = OPTUNA_DIR / f"{model_name}_{mode}_best_params.json"
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, ensure_ascii=False, indent=2)
    return result, output_path


# trial 진행과 안정성 비교 그래프 저장
def save_study_graph(summary):
    """모델별 trial Brier 진행과 평균·표준편차 관계를 이미지로 저장한다."""
    if summary.empty:
        raise ValueError("그래프로 저장할 완료 trial이 없습니다.")
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMAGE_DIR / "issue5_optuna_smoke_results.png"
    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    colors = {"catboost": "royalblue", "lightgbm": "seagreen"}
    for model_name, group in summary.groupby("model", sort=False):
        ordered = group.sort_values("trial")
        axes[0].plot(
            ordered["trial"],
            ordered["mean_brier"],
            marker="o",
            label=model_name,
            color=colors.get(model_name),
        )
        axes[1].scatter(
            group["fold_brier_std"],
            group["mean_brier"],
            s=70,
            alpha=0.8,
            label=model_name,
            color=colors.get(model_name),
        )
    axes[0].set_title("Optuna Trial Mean Brier")
    axes[0].set_xlabel("Trial")
    axes[0].set_ylabel("Mean Brier (lower is better)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_title("Performance and Fold Stability")
    axes[1].set_xlabel("Fold Brier standard deviation (lower is steadier)")
    axes[1].set_ylabel("Mean Brier (lower is better)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.suptitle("Issue 5 Time-based Optuna Check", fontsize=15, fontweight="bold")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


# 단일 모델 study 실행과 산출물 저장
def run_model_study(model_name, mode, train, folds, feature_columns, categorical_columns, threads):
    """요청 모델의 남은 trial만 실행하고 최적 설정과 요약표를 반환한다."""
    mode_setting = MODE_SETTINGS[mode]
    experiment_config = {
        "model": model_name,
        "mode": mode,
        "seed": SEED,
        "valid_seasons": list(VALID_SEASONS),
        "train_rows": len(train),
        "season_counts": {
            str(season): int(count)
            for season, count in train["season"].value_counts().sort_index().items()
        },
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "recency_decay": RECENCY_DECAY,
        "recency_minimum": RECENCY_MINIMUM,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    }
    study, database_path = prepare_study(model_name, mode, experiment_config)
    complete_count = len(
        study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    )
    remaining_trials = max(0, mode_setting["trials"] - complete_count)
    print(
        f"\n{model_name} {mode} study: 완료 {complete_count}회, "
        f"추가 {remaining_trials}회",
        flush=True,
    )
    if model_name == "catboost":
        objective = make_catboost_objective(
            train,
            folds,
            feature_columns,
            categorical_columns,
            mode,
            threads,
        )
    else:
        objective = make_lightgbm_objective(
            train,
            folds,
            feature_columns,
            categorical_columns,
            mode,
            threads,
        )
    if remaining_trials:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            n_jobs=1,
            gc_after_trial=True,
            show_progress_bar=True,
        )
    best_result, best_path = save_best_result(
        study,
        model_name,
        mode,
        database_path,
        experiment_config,
    )
    print(
        f"{model_name} 최적 평균 Brier={best_result['mean_brier']:.6f}, "
        f"Fold 표준편차={best_result['fold_brier_std']:.6f}",
        flush=True,
    )
    print(f"최적 설정 저장: {best_path}", flush=True)
    return study_to_frame(study, model_name, mode)


# 데이터 로딩부터 두 모델 스모크·정식 study까지 전체 실행
def main():
    """설정 검증, 시간 Fold 최적화와 비교 그래프 저장을 순서대로 수행한다."""
    args = parse_args()
    validate_run_settings(args.mode, args.model, args.threads)
    feature_columns, categorical_columns = load_issue4_feature_policy()

    # 대회 학습 데이터와 피처 정합성 확인
    data_dir = find_data_dir(PROJECT_ROOT)
    train, _, _ = load_competition_data(data_dir)
    missing = sorted(set(feature_columns + [TARGET_COL, "season", ID_COL]) - set(train.columns))
    if missing:
        raise ValueError(f"튜닝에 필요한 학습 컬럼이 없습니다: {missing}")
    mode_setting = MODE_SETTINGS[args.mode]
    train = sample_seasons_for_mode(
        train,
        mode_setting["max_rows_per_season"],
    )
    folds = make_temporal_folds(train, VALID_SEASONS)
    print(f"실행 모드: {args.mode}", flush=True)
    print(f"학습 표본: {len(train):,}행", flush=True)
    print(f"고정 피처: {len(feature_columns)}개", flush=True)
    print(
        "시간 Fold: "
        + ", ".join(
            f"{season} 검증 {len(valid_index):,}행"
            for season, (_, valid_index) in zip(VALID_SEASONS, folds)
        ),
        flush=True,
    )

    # 요청 모델별 독립 Optuna 실행
    model_names = (
        ("catboost", "lightgbm")
        if args.model == "both"
        else (args.model,)
    )
    summaries = []
    for model_name in model_names:
        summaries.append(
            run_model_study(
                model_name,
                args.mode,
                train,
                folds,
                feature_columns,
                categorical_columns,
                args.threads,
            )
        )
    summary = pd.concat(summaries, ignore_index=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    graph_path = save_study_graph(summary)
    print(f"trial 요약 저장: {SUMMARY_PATH}", flush=True)
    print(f"비교 그래프 저장: {graph_path}", flush=True)


if __name__ == "__main__":
    main()
