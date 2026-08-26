"""세 모델을 검증하고 Brier 최적 선택·보정 제출을 생성하는 스크립트."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


# 프로젝트 공통 모듈 검색 경로 등록
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import (  # noqa: E402
    apply_logit_intercept,
    encode_categories_from_training,
    find_best_logit_intercept,
    find_best_simplex_weights,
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


# 공식 베이스라인과 강한 LightGBM의 재현 설정
SEED = 42
STRING_CATEGORICAL_COLUMNS = ["top_bottom", "game_type", "base_state"]
LIGHTGBM_ITERATIONS = 290
CATBOOST_ITERATIONS = 377
set_seed(SEED)

# 이슈 6 결과와 제출 패키지 경로
OUTPUT_DIR = PROJECT_ROOT / "outputs"
IMAGE_DIR = PROJECT_ROOT / "docs" / "images"
PACKAGE_DIR = PROJECT_ROOT / "submissions" / "issue6_ensemble_code"
MODEL_DIR = PACKAGE_DIR / "model"
VALIDATION_PREDICTIONS_PATH = OUTPUT_DIR / "issue6_validation_predictions.csv"
RESULT_PATH = OUTPUT_DIR / "issue6_ensemble_result.json"
COMPARISON_PATH = OUTPUT_DIR / "issue6_model_comparison.csv"
GRAPH_PATH = IMAGE_DIR / "issue6_ensemble_comparison.png"
ZIP_PATH = PROJECT_ROOT / "submissions" / "submission_issue6_ensemble.zip"


# 실행 단계 인자 정의
def parse_args():
    """검증, 최종 학습 또는 전체 실행 단계를 읽는다."""
    parser = argparse.ArgumentParser(description="이슈 6 RF·LightGBM 앙상블 실행")
    parser.add_argument(
        "--stage",
        choices=("validate", "select", "final", "all"),
        default="all",
    )
    return parser.parse_args()


# 공식 운영진 RandomForest 파이프라인 생성
def make_random_forest(feature_columns):
    """공식 베이스라인과 같은 전처리·RandomForest 설정을 반환한다."""
    numeric_columns = [
        column
        for column in feature_columns
        if column not in STRING_CATEGORICAL_COLUMNS
    ]
    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                STRING_CATEGORICAL_COLUMNS,
            ),
            ("num", SimpleImputer(strategy="median"), numeric_columns),
        ]
    )
    return Pipeline(
        [
            ("pre", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    min_samples_leaf=200,
                    n_jobs=-1,
                    random_state=SEED,
                ),
            ),
        ]
    )


# 숫자형 순서를 유지하는 규제 LightGBM 생성
def make_lightgbm(n_estimators=2000):
    """최근 2024 검증에서 공식 RF보다 우수한 LightGBM 설정을 반환한다."""
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=500,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=10.0,
        objective="binary",
        random_state=SEED,
        n_jobs=6,
        verbosity=-1,
    )


# 문자열 3개만 범주 처리하는 규제 CatBoost 생성
def make_catboost(iterations=1000, verbose=100):
    """숫자형 순서를 유지하고 강한 규제를 적용한 CatBoost를 반환한다."""
    return CatBoostClassifier(
        iterations=iterations,
        learning_rate=0.03,
        depth=7,
        l2_leaf_reg=10.0,
        random_strength=1.0,
        loss_function="Logloss",
        eval_metric="BrierScore",
        random_seed=SEED,
        allow_writing_files=False,
        thread_count=6,
        verbose=verbose,
    )


# 학습 기준 LightGBM 범주 매핑 저장
def make_category_maps(frame):
    """문자열 범주형 컬럼의 학습 고유값과 정수 코드를 저장한다."""
    maps = {}
    for column in STRING_CATEGORICAL_COLUMNS:
        values = frame[column].astype("string").fillna("__MISSING__").unique()
        maps[column] = {
            str(value): int(code)
            for code, value in enumerate(values)
        }
    return maps


# 저장 범주 매핑을 사용한 LightGBM 입력 변환
def apply_category_maps(frame, category_maps):
    """저장된 학습 범주만 정수로 바꾸고 새 범주는 -1로 처리한다."""
    result = frame.copy()
    for column, mapping in category_maps.items():
        values = result[column].astype("string").fillna("__MISSING__")
        result[column] = values.map(mapping).fillna(-1).astype("int32")
    return result


# 원본·앙상블·보정 후보 공통 평가 행 생성
def make_score_row(name, y_true, probability):
    """모델 이름과 공통 지표·예측 분포를 한 행으로 반환한다."""
    scores = evaluate_predictions(y_true, probability)
    return {
        "model": name,
        **scores,
        "prediction_mean": float(np.mean(probability)),
        "prediction_std": float(np.std(probability)),
        "prediction_min": float(np.min(probability)),
        "prediction_max": float(np.max(probability)),
    }


# 2024 홀드아웃 RF·LightGBM 학습과 예측 저장
def train_validation_models(train, feature_columns):
    """2019~2023 학습·2024 검증의 RF·LightGBM·CatBoost 예측을 생성한다."""
    train_mask = train["season"] < 2024
    valid_mask = train["season"] == 2024
    X_train = train.loc[train_mask, feature_columns]
    y_train = train.loc[train_mask, TARGET_COL]
    X_valid = train.loc[valid_mask, feature_columns]
    y_valid = train.loc[valid_mask, TARGET_COL]

    # 운영진 RandomForest 기준 예측 생성
    random_forest = make_random_forest(feature_columns)
    started_at = perf_counter()
    random_forest.fit(X_train, y_train)
    rf_probability = positive_class_probability(random_forest, X_valid)
    print(f"RandomForest 검증 학습 완료: {perf_counter() - started_at:.1f}초", flush=True)

    # 문자열 3개만 범주 처리한 LightGBM 예측 생성
    X_train_lgbm, X_valid_lgbm = encode_categories_from_training(
        X_train,
        X_valid,
        STRING_CATEGORICAL_COLUMNS,
    )
    lightgbm = make_lightgbm()
    started_at = perf_counter()
    lightgbm.fit(
        X_train_lgbm,
        y_train,
        eval_set=[(X_valid_lgbm, y_valid)],
        eval_metric="binary_logloss",
        categorical_feature=STRING_CATEGORICAL_COLUMNS,
        callbacks=[
            lgb.early_stopping(100, verbose=False),
            lgb.log_evaluation(100),
        ],
    )
    lgbm_probability = positive_class_probability(lightgbm, X_valid_lgbm)
    print(
        f"LightGBM 검증 학습 완료: {perf_counter() - started_at:.1f}초, "
        f"best_iteration={lightgbm.best_iteration_}",
        flush=True,
    )

    # 숫자형 순서를 유지한 규제 CatBoost 예측 생성
    catboost = make_catboost()
    started_at = perf_counter()
    catboost.fit(
        X_train,
        y_train,
        cat_features=STRING_CATEGORICAL_COLUMNS,
        eval_set=(X_valid, y_valid),
        early_stopping_rounds=100,
    )
    catboost_probability = positive_class_probability(catboost, X_valid)
    print(
        f"CatBoost 검증 학습 완료: {perf_counter() - started_at:.1f}초, "
        f"best_iteration={catboost.get_best_iteration()}",
        flush=True,
    )

    predictions = pd.DataFrame(
        {
            ID_COL: train.loc[valid_mask, ID_COL].to_numpy(),
            "season": train.loc[valid_mask, "season"].to_numpy(),
            TARGET_COL: y_valid.to_numpy(),
            "random_forest_probability": rf_probability,
            "lightgbm_probability": lgbm_probability,
            "catboost_probability": catboost_probability,
        }
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        VALIDATION_PREDICTIONS_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    return predictions, {
        "lightgbm": int(lightgbm.best_iteration_),
        "catboost": int(catboost.get_best_iteration() + 1),
    }


# 세 모델의 가중치·확률 절편 선택과 비교표 생성
def select_ensemble(validation_predictions):
    """2024 Brier로 비음수 가중치와 선택적 logit 절편을 결정한다."""
    y_true = validation_predictions[TARGET_COL].to_numpy(dtype=float)
    probabilities = {
        "random_forest": validation_predictions["random_forest_probability"].to_numpy(),
        "lightgbm": validation_predictions["lightgbm_probability"].to_numpy(),
        "catboost": validation_predictions["catboost_probability"].to_numpy(),
    }

    # 약한 모델을 0까지 제외할 수 있는 연속 단체 가중치 탐색
    weight_result = find_best_simplex_weights(y_true, probabilities)
    ensemble_probability = sum(
        weight_result["weights"][name] * probability
        for name, probability in probabilities.items()
    )

    # 확률 순위를 유지하는 전체 수준 편향 보정
    intercept_result = find_best_logit_intercept(
        y_true,
        ensemble_probability,
        lower=-0.25,
        upper=0.25,
        step=0.001,
    )
    calibrated_probability = apply_logit_intercept(
        ensemble_probability,
        intercept_result["intercept"],
    )

    comparison = pd.DataFrame(
        [
            make_score_row("Official RandomForest", y_true, probabilities["random_forest"]),
            make_score_row("Numeric LightGBM", y_true, probabilities["lightgbm"]),
            make_score_row("Numeric CatBoost", y_true, probabilities["catboost"]),
            make_score_row("Weighted Ensemble", y_true, ensemble_probability),
            make_score_row("Calibrated Ensemble", y_true, calibrated_probability),
        ]
    ).sort_values("brier")
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")

    result = {
        "validation_season": 2024,
        "feature_columns": [
            column
            for column in pd.read_csv(
                find_data_dir(PROJECT_ROOT) / "test.csv",
                nrows=0,
            ).columns
            if column != ID_COL
        ],
        "categorical_columns": STRING_CATEGORICAL_COLUMNS,
        "weights": weight_result["weights"],
        "logit_intercept": intercept_result["intercept"],
        "raw_ensemble_brier": weight_result["brier"],
        "calibrated_ensemble_brier": intercept_result["brier"],
        "validation_target_rate": float(y_true.mean()),
        "comparison": comparison.to_dict(orient="records"),
        "seed": SEED,
    }
    with RESULT_PATH.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, ensure_ascii=False, indent=2)
    print(comparison.to_string(index=False), flush=True)
    print(
        f"선택 가중치: {weight_result['weights']}, "
        f"logit 절편={intercept_result['intercept']:.3f}",
        flush=True,
    )
    return result, comparison


# 모델·앙상블 성능과 평균 편향 그래프 저장
def save_comparison_graph(comparison, target_rate):
    """BSS와 평균 예측·실제 성공률 차이를 한 이미지로 저장한다."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ordered = comparison.sort_values("brier", ascending=False)
    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].barh(ordered["model"], ordered["bss"], color="royalblue")
    axes[0].set_title("2024 Brier Skill Score")
    axes[0].set_xlabel("BSS (higher is better)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(ordered["model"], ordered["prediction_mean"], color="seagreen")
    axes[1].axvline(target_rate, color="crimson", linestyle="--", label="Actual rate")
    axes[1].set_title("Mean Prediction Bias")
    axes[1].set_xlabel("Mean probability")
    axes[1].legend()
    axes[1].grid(axis="x", alpha=0.25)
    figure.suptitle("Issue 6: Baseline Audit and Ensemble", fontsize=15, fontweight="bold")
    figure.tight_layout()
    figure.savefig(GRAPH_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


# 전체 데이터 재학습과 제출 모델 저장
def train_final_models(train, feature_columns, best_iterations, weights):
    """양의 앙상블 가중치를 받은 모델만 전체 데이터로 재학습해 저장한다."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename in ("random_forest.pkl", "lightgbm.txt", "catboost.cbm"):
        path = MODEL_DIR / filename
        if path.exists():
            path.unlink()
    X = train.loc[:, feature_columns]
    y = train[TARGET_COL]

    # 양의 가중치 RandomForest 전체 재학습
    if weights.get("random_forest", 0) > 1e-8:
        random_forest = make_random_forest(feature_columns)
        started_at = perf_counter()
        random_forest.fit(X, y)
        joblib.dump(random_forest, MODEL_DIR / "random_forest.pkl", compress=3)
        print(f"최종 RandomForest 저장: {perf_counter() - started_at:.1f}초", flush=True)

    # 양의 가중치 LightGBM 전체 재학습
    category_maps = make_category_maps(X)
    if weights.get("lightgbm", 0) > 1e-8:
        X_lgbm = apply_category_maps(X, category_maps)
        lightgbm = make_lightgbm(n_estimators=best_iterations["lightgbm"])
        started_at = perf_counter()
        lightgbm.fit(
            X_lgbm,
            y,
            categorical_feature=STRING_CATEGORICAL_COLUMNS,
            callbacks=[lgb.log_evaluation(0)],
        )
        lightgbm.booster_.save_model(str(MODEL_DIR / "lightgbm.txt"))
        print(f"최종 LightGBM 저장: {perf_counter() - started_at:.1f}초", flush=True)

    # 양의 가중치 CatBoost 전체 재학습
    if weights.get("catboost", 0) > 1e-8:
        catboost = make_catboost(
            iterations=best_iterations["catboost"],
            verbose=100,
        )
        started_at = perf_counter()
        catboost.fit(X, y, cat_features=STRING_CATEGORICAL_COLUMNS)
        catboost.save_model(str(MODEL_DIR / "catboost.cbm"))
        print(f"최종 CatBoost 저장: {perf_counter() - started_at:.1f}초", flush=True)
    return category_maps


# 제출 메타데이터와 ZIP 생성
def build_submission_package(result, category_maps, best_iterations):
    """추론 설정을 저장하고 공식 최상위 구조의 ZIP을 생성한다."""
    metadata = {
        "feature_columns": result["feature_columns"],
        "categorical_columns": STRING_CATEGORICAL_COLUMNS,
        "category_maps": category_maps,
        "weights": result["weights"],
        "logit_intercept": result["logit_intercept"],
        "best_iterations": best_iterations,
        "positive_class": 1,
        "seed": SEED,
    }
    with (MODEL_DIR / "metadata.json").open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, ensure_ascii=False, indent=2)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE_DIR.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(PACKAGE_DIR))
    print(f"제출 ZIP 생성: {ZIP_PATH}", flush=True)


# 검증·선택·최종 학습 전체 실행
def main():
    """공식 기준 재현부터 앙상블 제출 패키지까지 요청 단계를 실행한다."""
    args = parse_args()
    data_dir = find_data_dir(PROJECT_ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage in {"validate", "all"}:
        train, test, _ = load_competition_data(data_dir)
        feature_columns = [column for column in test.columns if column != ID_COL]
        validation_predictions, best_iterations = train_validation_models(
            train,
            feature_columns,
        )
    elif args.stage == "select":
        if not VALIDATION_PREDICTIONS_PATH.exists():
            raise FileNotFoundError("저장된 이슈 6 검증 예측이 없습니다.")
        validation_predictions = pd.read_csv(VALIDATION_PREDICTIONS_PATH)
        required = {
            TARGET_COL,
            "random_forest_probability",
            "lightgbm_probability",
            "catboost_probability",
        }
        missing = sorted(required - set(validation_predictions.columns))
        if missing:
            raise ValueError(f"저장된 검증 예측 컬럼이 부족합니다: {missing}")
        best_iterations = {
            "lightgbm": LIGHTGBM_ITERATIONS,
            "catboost": CATBOOST_ITERATIONS,
        }

    if args.stage in {"validate", "select", "all"}:
        result, comparison = select_ensemble(validation_predictions)
        result["best_iterations"] = best_iterations
        with RESULT_PATH.open("w", encoding="utf-8") as output_file:
            json.dump(result, output_file, ensure_ascii=False, indent=2)
        save_comparison_graph(comparison, result["validation_target_rate"])
    else:
        with RESULT_PATH.open(encoding="utf-8") as input_file:
            result = json.load(input_file)
        best_iterations = result["best_iterations"]

    if args.stage in {"final", "all"}:
        if args.stage == "final":
            train, test, _ = load_competition_data(data_dir)
            feature_columns = [column for column in test.columns if column != ID_COL]
        category_maps = train_final_models(
            train,
            feature_columns,
            best_iterations,
            result["weights"],
        )
        build_submission_package(result, category_maps, best_iterations)
        if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size == 0:
            raise ValueError("최종 제출 ZIP이 정상적으로 생성되지 않았습니다.")


if __name__ == "__main__":
    main()
