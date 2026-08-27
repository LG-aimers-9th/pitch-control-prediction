"""V9를 기준으로 피처 그룹과 CatBoost 설정을 안정성 목적함수로 최적화하는 스크립트."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

from catboost import CatBoostClassifier
import numpy as np
import optuna
import pandas as pd


# 프로젝트 공통 모듈 검색 경로 등록
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.issue17_v9_reproduction import (  # noqa: E402
    CONTEXT_FEATURE_COLUMNS,
    INSEASON_FEATURE_COLUMNS,
)
from src.modeling import (  # noqa: E402
    apply_logit_intercept,
    estimate_robust_target_rate,
    find_logit_offset_for_mean,
    make_config_fingerprint,
    positive_class_probability,
)
from src.utils import ID_COL, TARGET_COL, brier_score, find_data_dir, load_competition_data  # noqa: E402
from src.v10_features import (  # noqa: E402
    CONDITIONAL_HISTORY_FEATURE_COLUMNS,
    INTERACTION_FEATURE_COLUMNS,
    PRESSURE_FEATURE_COLUMNS,
    RELIABILITY_FEATURE_COLUMNS,
    V10_CATEGORICAL_COLUMNS,
    add_conditional_history_features,
    add_v10_row_features,
)
from src.v9_features import (  # noqa: E402
    CAREER_PROFILE_FEATURE_COLUMNS,
    INSEASON_SPECS,
    V9_CATEGORICAL_COLUMNS,
    add_career_profile_features,
    add_inseason_features,
    add_v9_context_features,
    build_career_cumulative_tables,
    build_end_of_history_priors,
    build_season_start_priors,
    calculate_inseason_global_priors,
)


# 사용자가 제공한 공개 988.94점 V9의 고정 기준 설정
V9_BASELINE_PARAMS = {
    "iterations": 300,
    "learning_rate": 0.05032668635,
    "depth": 5,
    "l2_leaf_reg": 30.44586372,
    "subsample": 0.7980170846,
    "random_strength": 1.0,
}
SEED = 1
THREADS = 6
SMOOTHING = 50.0

# 2022 체제 단절 Fold를 제외한 의사결정 검증 구간
DECISION_FOLDS = (
    "2023_full",
    "2024_full",
    "2024_09_10",
)
REFERENCE_ONLY_FOLDS = ("2022_full",)

# 실행 규모별 trial·표본·반복 수 설정
MODE_SETTINGS = {
    "smoke": {
        "trials": 5,
        "rows_per_season": 5000,
        "iteration_low": 40,
        "iteration_high": 80,
    },
    "pilot": {
        "trials": 17,
        "rows_per_season": 20000,
        "iteration_low": 150,
        "iteration_high": 300,
    },
    "quick": {
        "trials": 31,
        "rows_per_season": 50000,
        "iteration_low": 150,
        "iteration_high": 350,
    },
    "full": {
        "trials": 61,
        "rows_per_season": None,
        "iteration_low": 250,
        "iteration_high": 600,
    },
}

# Optuna가 독립적으로 선택할 신규 피처 그룹
FEATURE_GROUPS = {
    "conditional_history": CONDITIONAL_HISTORY_FEATURE_COLUMNS,
    "reliability": RELIABILITY_FEATURE_COLUMNS,
    "pressure": PRESSURE_FEATURE_COLUMNS,
    "interaction": INTERACTION_FEATURE_COLUMNS,
    "pitcher_recent_career": [
        "p_lag1_success",
        "p_lag1_middle",
        "p_lag1_reverse",
        "p_lag1_n",
        "p_log_lag1_n",
        "p_in_vs_lag1",
    ],
    "pitcher_long_career": [
        "p_lag2_success",
        "p_lag3p_success",
        "p_log_lag2_n",
        "p_log_lag3p_n",
        "p_trend",
        "p_lag1_vs_old",
        "p_vol",
    ],
    "batter_recent_career": [
        "b_lag1_success",
        "b_lag1_middle",
        "b_lag1_n",
        "b_log_lag1_n",
        "b_in_vs_lag1",
    ],
    "batter_long_career": [
        "b_lag2_success",
        "b_lag3p_success",
        "b_log_lag2_n",
        "b_log_lag3p_n",
        "b_trend",
        "b_lag1_vs_old",
        "b_vol",
    ],
}

# 이슈 19 Optuna 산출물 경로
OPTUNA_DIR = PROJECT_ROOT / "outputs" / "optuna"
RESULT_PATH = PROJECT_ROOT / "outputs" / "issue19_optuna_summary.json"
TRIAL_PATH = PROJECT_ROOT / "outputs" / "issue19_optuna_trials.csv"
PRESSURE_CONFIRM_PATH = PROJECT_ROOT / "outputs" / "issue19_pressure_full.json"


# 명령행 실행 설정 정의
def parse_args():
    """실행 규모, CPU 스레드 수와 참고 Fold 실행 여부를 읽는다."""
    parser = argparse.ArgumentParser(description="이슈 19 V9 피처 Optuna 최적화")
    parser.add_argument("--mode", choices=tuple(MODE_SETTINGS), default="smoke")
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument(
        "--include-reference-fold",
        action="store_true",
        help="2022_full 결과를 참고용으로만 추가 계산",
    )
    parser.add_argument(
        "--confirm-pressure",
        action="store_true",
        help="전체 데이터에서 V9와 압박 피처만 비교",
    )
    return parser.parse_args()


# 잘못된 실행 설정 조기 차단
def validate_run_settings(mode, threads):
    """지원 모드와 양의 CPU 스레드 수를 검사한다."""
    if mode not in MODE_SETTINGS:
        raise ValueError(f"지원하지 않는 실행 모드입니다: {mode}")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads는 1 이상의 정수여야 합니다.")
    return True


# 원본 시간 구간 정의 생성
def make_fold_masks(frame, include_reference=False):
    """의사결정 Fold와 선택적인 2022 참고 Fold의 학습·검증 마스크를 반환한다."""
    folds = {
        "2023_full": (frame["season"] < 2023, frame["season"] == 2023),
        "2024_full": (frame["season"] < 2024, frame["season"] == 2024),
        "2024_09_10": (
            (frame["season"] < 2024)
            | ((frame["season"] == 2024) & (frame["game_month"] <= 8)),
            (frame["season"] == 2024) & (frame["game_month"] >= 9),
        ),
    }
    if include_reference:
        folds["2022_full"] = (frame["season"] < 2022, frame["season"] == 2022)
    if any(name in REFERENCE_ONLY_FOLDS for name in DECISION_FOLDS):
        raise ValueError("2022 참고 Fold는 Optuna 의사결정 Fold에 포함할 수 없습니다.")
    return folds


# 시즌별 동일 상한의 재현 가능한 표본 생성
def sample_by_season(frame, rows_per_season):
    """원본 prior 계산 이후 모델 학습용 행만 시즌별 동일 상한으로 표본 추출한다."""
    if rows_per_season is None:
        return frame.reset_index(drop=True).copy()
    sampled = []
    for season, group in frame.groupby("season", sort=True):
        sampled.append(
            group.sample(
                n=min(len(group), int(rows_per_season)),
                random_state=42 + int(season),
            )
        )
    return (
        pd.concat(sampled)
        .sort_values(["season", ID_COL], kind="stable")
        .reset_index(drop=True)
    )


# 한 시간 Fold의 V9·V10 전체 후보 피처 생성
def build_fold_features(train_raw, valid_raw, base_feature_columns, rows_per_season):
    """전체 과거로 prior를 만든 뒤 표본 행에 누수 없는 후보 피처를 생성한다."""
    global_priors = calculate_inseason_global_priors(train_raw)
    training_priors = {
        prefix: build_season_start_priors(train_raw, prefix)
        for prefix in INSEASON_SPECS
    }
    same_validation_season = int(valid_raw["season"].min()) <= int(train_raw["season"].max())
    if same_validation_season:
        validation_priors = training_priors
        validation_join_on_season = True
    else:
        validation_priors = {
            prefix: build_end_of_history_priors(train_raw, prefix)
            for prefix in INSEASON_SPECS
        }
        validation_join_on_season = False
    target_season = int(valid_raw["season"].max())
    career_tables = build_career_cumulative_tables(train_raw, target_season=target_season)

    # 현재 학습 행 이전과 전체 학습 구간만 사용하는 선수×상황 조건부 이력 생성
    train_with_history, valid_with_history = add_conditional_history_features(
        train_raw,
        valid_raw,
        smoothing=100.0,
        prior_probability=0.5,
    )

    # 표본 모드에서도 prior와 커리어 상태는 전체 과거 데이터에서 계산
    train_sample = sample_by_season(train_with_history, rows_per_season)
    valid_sample = sample_by_season(valid_with_history, rows_per_season)
    train_features = add_inseason_features(
        train_sample,
        training_priors,
        global_priors,
        smoothing=SMOOTHING,
        join_on_season=True,
    )
    valid_features = add_inseason_features(
        valid_sample,
        validation_priors,
        global_priors,
        smoothing=SMOOTHING,
        join_on_season=validation_join_on_season,
    )
    train_features = add_career_profile_features(
        train_features, career_tables, global_priors, smoothing=SMOOTHING
    )
    valid_features = add_career_profile_features(
        valid_features, career_tables, global_priors, smoothing=SMOOTHING
    )
    train_features = add_v10_row_features(add_v9_context_features(train_features))
    valid_features = add_v10_row_features(add_v9_context_features(valid_features))

    v9_columns = [*base_feature_columns, *CONTEXT_FEATURE_COLUMNS, *INSEASON_FEATURE_COLUMNS]
    all_candidate_columns = [
        *v9_columns,
        *CONDITIONAL_HISTORY_FEATURE_COLUMNS,
        *RELIABILITY_FEATURE_COLUMNS,
        *PRESSURE_FEATURE_COLUMNS,
        *INTERACTION_FEATURE_COLUMNS,
        *CAREER_PROFILE_FEATURE_COLUMNS,
    ]
    missing = sorted(
        (set(all_candidate_columns) - set(train_features.columns))
        | (set(all_candidate_columns) - set(valid_features.columns))
    )
    if missing:
        raise ValueError(f"Optuna 후보 피처가 부족합니다: {missing}")
    return train_features, valid_features, v9_columns


# Optuna 선택 결과를 실제 피처 목록으로 변환
def select_feature_columns(v9_columns, enabled_groups):
    """V9 기준 피처 뒤에 활성화된 신규 그룹을 중복 없이 연결한다."""
    unknown = sorted(set(enabled_groups) - set(FEATURE_GROUPS))
    if unknown:
        raise ValueError(f"지원하지 않는 피처 그룹입니다: {unknown}")
    columns = list(v9_columns)
    for group_name in FEATURE_GROUPS:
        if bool(enabled_groups.get(group_name, False)):
            columns.extend(FEATURE_GROUPS[group_name])
    if len(columns) != len(set(columns)):
        raise ValueError("선택된 피처 목록에 중복 컬럼이 있습니다.")
    return columns


# Fold별 기준 대비 악화와 변동성을 함께 반영한 목적함수 계산
def make_stability_objective_score(
    fold_briers,
    baseline_briers,
    added_feature_count,
    std_weight=0.35,
    worst_weight=0.50,
    feature_penalty=0.002,
):
    """V9 대비 Fold별 Brier 변화에 표준편차·최악 Fold·복잡도 패널티를 더한다."""
    if set(fold_briers) != set(baseline_briers):
        raise ValueError("trial과 V9 기준 Fold 구성이 같아야 합니다.")
    if any(name in REFERENCE_ONLY_FOLDS for name in fold_briers):
        raise ValueError("2022 참고 Fold는 Optuna 목적함수에 포함할 수 없습니다.")
    deltas = np.array(
        [
            (float(fold_briers[name]) - float(baseline_briers[name])) * 100000.0
            for name in DECISION_FOLDS
            if name in fold_briers
        ],
        dtype=float,
    )
    if deltas.size != len(DECISION_FOLDS) or not np.isfinite(deltas).all():
        raise ValueError("모든 의사결정 Fold의 유한한 Brier가 필요합니다.")
    if isinstance(added_feature_count, bool) or int(added_feature_count) < 0:
        raise ValueError("추가 피처 수는 0 이상의 정수여야 합니다.")
    return float(
        deltas.mean()
        + float(std_weight) * deltas.std(ddof=0)
        + float(worst_weight) * max(0.0, deltas.max())
        + float(feature_penalty) * int(added_feature_count)
    )


# V9 blind calibration을 학습 구간 정보만으로 적용
def make_blind_calibrated_predictions(model, train_features, valid_features, feature_columns):
    """최신 학습 시즌 예측을 과거 추세 목표에 맞춘 뒤 검증 확률을 반환한다."""
    raw_valid = positive_class_probability(model, valid_features[feature_columns])
    latest_season = int(train_features["season"].max())
    latest_mask = train_features["season"] == latest_season
    raw_latest = positive_class_probability(
        model, train_features.loc[latest_mask, feature_columns]
    )
    target = estimate_robust_target_rate(
        train_features,
        target_year=int(valid_features["season"].max()),
    )["target_rate"]
    anchor = float(raw_latest.mean())
    capped_target = min(anchor, max(float(target), anchor - 0.08))
    offset = (
        find_logit_offset_for_mean(raw_latest, capped_target)
        if capped_target < anchor - 1e-9
        else 0.0
    )
    return apply_logit_intercept(raw_valid, offset), float(offset)


# 리그 체제 단절을 반영한 Fold별 채점 행 선택
def make_fold_scoring_mask(fold_name, valid_features):
    """2023은 정상적으로 이어진 R리그만, 나머지 Fold는 전체 행을 채점한다."""
    if fold_name not in DECISION_FOLDS:
        raise ValueError(f"지원하지 않는 의사결정 Fold입니다: {fold_name}")
    if fold_name == "2023_full":
        mask = valid_features["game_type"].to_numpy() == 0
    else:
        mask = np.ones(len(valid_features), dtype=bool)
    if not np.any(mask):
        raise ValueError(f"{fold_name} 채점 대상 행이 없습니다.")
    return mask


# 한 고정 설정의 모든 Fold Brier 계산
def evaluate_configuration(fold_payloads, feature_columns, params, threads):
    """동일한 피처와 CatBoost 설정을 모든 의사결정 Fold에서 평가한다."""
    fold_briers = {}
    fold_offsets = {}
    for fold_name in DECISION_FOLDS:
        train_features, valid_features, _ = fold_payloads[fold_name]
        categorical_columns = [
            column
            for column in [*V9_CATEGORICAL_COLUMNS, *V10_CATEGORICAL_COLUMNS]
            if column in feature_columns
        ]
        model = CatBoostClassifier(
            **params,
            loss_function="Logloss",
            eval_metric="BrierScore",
            boosting_type="Plain",
            bootstrap_type="Bernoulli",
            random_seed=SEED,
            allow_writing_files=False,
            thread_count=int(threads),
            verbose=False,
        )
        model.fit(
            train_features[feature_columns],
            train_features[TARGET_COL],
            cat_features=categorical_columns,
            verbose=False,
        )
        probability, offset = make_blind_calibrated_predictions(
            model, train_features, valid_features, feature_columns
        )
        scoring_mask = make_fold_scoring_mask(fold_name, valid_features)
        fold_briers[fold_name] = brier_score(
            valid_features.loc[scoring_mask, TARGET_COL],
            probability[scoring_mask],
        )
        fold_offsets[fold_name] = offset
        del model, probability
        gc.collect()
    return fold_briers, fold_offsets


# 실행 규모에 맞는 보수적 CatBoost 탐색값 생성
def suggest_params(trial, mode):
    """V9 주변의 정규화가 강한 CatBoost 파라미터를 제안한다."""
    setting = MODE_SETTINGS[mode]
    return {
        "iterations": trial.suggest_int(
            "iterations", setting["iteration_low"], setting["iteration_high"]
        ),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
        "depth": trial.suggest_int("depth", 4, 7),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 15.0, 60.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.90),
        "random_strength": trial.suggest_float("random_strength", 0.0, 3.0),
    }


# SQLite Optuna study 생성과 설정 지문 검사
def prepare_study(mode, experiment_config):
    """실험 설정이 같은 SQLite study만 안전하게 생성하거나 재개한다."""
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    database_path = OPTUNA_DIR / f"issue19_{mode}_v4.db"
    study = optuna.create_study(
        study_name=f"issue19_v9_features_{mode}_v4",
        storage=f"sqlite:///{database_path.resolve()}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
        load_if_exists=True,
    )
    fingerprint = make_config_fingerprint(experiment_config)
    saved = study.user_attrs.get("config_fingerprint")
    if saved is not None and saved != fingerprint:
        raise ValueError("기존 Optuna study와 현재 피처·Fold 설정이 다릅니다.")
    if saved is None:
        study.set_user_attr("config_fingerprint", fingerprint)
        study.set_user_attr("experiment_config", experiment_config)
    finished_trials = sum(trial.state.is_finished() for trial in study.trials)
    if finished_trials:
        study = optuna.load_study(
            study_name=f"issue19_v9_features_{mode}_v4",
            storage=storage,
            sampler=optuna.samplers.TPESampler(seed=SEED + finished_trials),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
        )
    return study, database_path


# V9 기준 설정을 Optuna의 첫 번째 비교 trial로 예약
def enqueue_v9_baseline_trial(study, mode):
    """신규 후보가 V9보다 나쁠 때 V9가 study best로 남도록 기준 trial을 등록한다."""
    if study.trials:
        return False
    setting = MODE_SETTINGS[mode]
    baseline_iterations = 80 if mode == "smoke" else 300
    baseline_trial = {
        **{f"use_{group_name}": False for group_name in FEATURE_GROUPS},
        "iterations": int(
            np.clip(
                baseline_iterations,
                setting["iteration_low"],
                setting["iteration_high"],
            )
        ),
        "learning_rate": V9_BASELINE_PARAMS["learning_rate"],
        "depth": V9_BASELINE_PARAMS["depth"],
        "l2_leaf_reg": V9_BASELINE_PARAMS["l2_leaf_reg"],
        "subsample": V9_BASELINE_PARAMS["subsample"],
        "random_strength": V9_BASELINE_PARAMS["random_strength"],
    }
    study.enqueue_trial(baseline_trial)
    return True


# 각 신규 피처 묶음의 단독 효과를 확인할 anchor trial 예약
def enqueue_feature_anchor_trials(study, mode):
    """V9 파라미터를 고정하고 피처 그룹 하나만 켠 비교 trial을 예약한다."""
    if any(trial.state.is_finished() for trial in study.trials) or len(study.trials) > 1:
        return 0
    setting = MODE_SETTINGS[mode]
    baseline_iterations = 80 if mode == "smoke" else 300
    common = {
        "iterations": int(
            np.clip(
                baseline_iterations,
                setting["iteration_low"],
                setting["iteration_high"],
            )
        ),
        "learning_rate": V9_BASELINE_PARAMS["learning_rate"],
        "depth": V9_BASELINE_PARAMS["depth"],
        "l2_leaf_reg": V9_BASELINE_PARAMS["l2_leaf_reg"],
        "subsample": V9_BASELINE_PARAMS["subsample"],
        "random_strength": V9_BASELINE_PARAMS["random_strength"],
    }
    for enabled_name in FEATURE_GROUPS:
        study.enqueue_trial(
            {
                **{
                    f"use_{group_name}": group_name == enabled_name
                    for group_name in FEATURE_GROUPS
                },
                **common,
            }
        )
    return len(FEATURE_GROUPS)


# Optuna objective 생성
def make_objective(fold_payloads, v9_columns, baseline_briers, mode, threads):
    """피처 그룹과 CatBoost 설정을 함께 평가하는 안정성 objective를 반환한다."""
    def objective(trial):
        enabled_groups = {
            group_name: trial.suggest_categorical(f"use_{group_name}", [False, True])
            for group_name in FEATURE_GROUPS
        }
        feature_columns = select_feature_columns(v9_columns, enabled_groups)
        params = suggest_params(trial, mode)
        started_at = perf_counter()
        fold_briers, fold_offsets = evaluate_configuration(
            fold_payloads, feature_columns, params, threads
        )
        added_count = len(feature_columns) - len(v9_columns)
        objective_score = make_stability_objective_score(
            fold_briers, baseline_briers, added_count
        )
        deltas = {
            name: (fold_briers[name] - baseline_briers[name]) * 100000.0
            for name in DECISION_FOLDS
        }
        trial.set_user_attr("enabled_groups", enabled_groups)
        trial.set_user_attr("feature_count", len(feature_columns))
        trial.set_user_attr("fold_briers", fold_briers)
        trial.set_user_attr("fold_deltas_x100k", deltas)
        trial.set_user_attr("fold_offsets", fold_offsets)
        trial.set_user_attr("elapsed_seconds", perf_counter() - started_at)
        return objective_score

    return objective


# 완료 trial을 CSV 행 구조로 변환
def make_trial_table(study):
    """모든 Optuna trial의 설정과 Fold 결과를 읽기 쉬운 표로 반환한다."""
    rows = []
    for trial in study.trials:
        row = {
            "trial": trial.number,
            "state": trial.state.name,
            "objective": trial.value,
            **trial.params,
        }
        row.update(
            {
                "feature_count": trial.user_attrs.get("feature_count"),
                "elapsed_seconds": trial.user_attrs.get("elapsed_seconds"),
            }
        )
        for fold_name, value in trial.user_attrs.get("fold_briers", {}).items():
            row[f"{fold_name}_brier"] = value
        for fold_name, value in trial.user_attrs.get("fold_deltas_x100k", {}).items():
            row[f"{fold_name}_delta_x100k"] = value
        rows.append(row)
    return pd.DataFrame(rows)


# 이슈 19 smoke·quick·full 최적화 실행
def main():
    """V9 기준선 생성, SQLite Optuna 재개와 결과 저장을 순서대로 수행한다."""
    args = parse_args()
    validate_run_settings(args.mode, args.threads)
    setting = MODE_SETTINGS[args.mode]
    data_dir = find_data_dir(PROJECT_ROOT)
    train, test, _ = load_competition_data(data_dir)
    base_feature_columns = [column for column in test.columns if column != ID_COL]
    fold_masks = make_fold_masks(train, include_reference=args.include_reference_fold)

    # Optuna가 재사용할 의사결정 Fold 피처를 한 번만 생성
    fold_payloads = {}
    for fold_name in DECISION_FOLDS:
        train_mask, valid_mask = fold_masks[fold_name]
        print(f"{fold_name} 피처 생성 시작", flush=True)
        fold_payloads[fold_name] = build_fold_features(
            train.loc[train_mask].copy(),
            train.loc[valid_mask].copy(),
            base_feature_columns,
            setting["rows_per_season"],
        )
        print(
            f"{fold_name} 피처 생성 완료: "
            f"train={len(fold_payloads[fold_name][0]):,}, "
            f"valid={len(fold_payloads[fold_name][1]):,}",
            flush=True,
        )

    # 실행 모드에서도 동일 반복 수를 사용하는 V9 기준선 생성
    baseline_params = dict(V9_BASELINE_PARAMS)
    if args.mode != "full":
        baseline_params["iterations"] = setting["iteration_high"]
    v9_columns = fold_payloads[DECISION_FOLDS[0]][2]
    print("V9 고정 기준선 평가 시작", flush=True)
    baseline_briers, baseline_offsets = evaluate_configuration(
        fold_payloads, v9_columns, baseline_params, args.threads
    )
    print("V9 기준 Fold Brier:", baseline_briers, flush=True)

    # Pilot best인 압박 피처의 전체 데이터 단독 재검증
    if args.confirm_pressure:
        pressure_columns = select_feature_columns(
            v9_columns,
            {"pressure": True},
        )
        pressure_briers, pressure_offsets = evaluate_configuration(
            fold_payloads,
            pressure_columns,
            V9_BASELINE_PARAMS,
            args.threads,
        )
        confirmation = {
            "mode": args.mode,
            "feature_count": len(pressure_columns),
            "baseline_briers": baseline_briers,
            "pressure_briers": pressure_briers,
            "delta_x100k": {
                name: (pressure_briers[name] - baseline_briers[name]) * 100000.0
                for name in DECISION_FOLDS
            },
            "objective": make_stability_objective_score(
                pressure_briers,
                baseline_briers,
                len(pressure_columns) - len(v9_columns),
            ),
            "baseline_offsets": baseline_offsets,
            "pressure_offsets": pressure_offsets,
        }
        PRESSURE_CONFIRM_PATH.parent.mkdir(parents=True, exist_ok=True)
        PRESSURE_CONFIRM_PATH.write_text(
            json.dumps(confirmation, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(confirmation, ensure_ascii=False, indent=2), flush=True)
        return

    experiment_config = {
        "mode": args.mode,
        "decision_folds": list(DECISION_FOLDS),
        "reference_only_folds": list(REFERENCE_ONLY_FOLDS),
        "rows_per_season": setting["rows_per_season"],
        "v9_feature_count": len(v9_columns),
        "feature_groups": FEATURE_GROUPS,
        "search_space_version": 4,
    }
    study, database_path = prepare_study(args.mode, experiment_config)
    if not study.trials:
        enqueue_v9_baseline_trial(study, args.mode)
        enqueue_feature_anchor_trials(study, args.mode)
    finished_trials = sum(trial.state.is_finished() for trial in study.trials)
    remaining_trials = max(0, int(setting["trials"]) - finished_trials)
    if remaining_trials:
        study.optimize(
            make_objective(
                fold_payloads,
                v9_columns,
                baseline_briers,
                args.mode,
                args.threads,
            ),
            n_trials=remaining_trials,
            gc_after_trial=True,
        )

    trial_table = make_trial_table(study)
    TRIAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    trial_table.to_csv(TRIAL_PATH, index=False, encoding="utf-8-sig")
    completed = [trial for trial in study.trials if trial.value is not None]
    result = {
        "mode": args.mode,
        "database_path": str(database_path),
        "decision_folds": list(DECISION_FOLDS),
        "reference_only_folds": list(REFERENCE_ONLY_FOLDS),
        "baseline_briers": baseline_briers,
        "baseline_offsets": baseline_offsets,
        "completed_trials": len(completed),
        "best_trial": study.best_trial.number if completed else None,
        "best_objective": study.best_value if completed else None,
        "best_params": study.best_trial.params if completed else None,
        "best_user_attrs": study.best_trial.user_attrs if completed else None,
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
