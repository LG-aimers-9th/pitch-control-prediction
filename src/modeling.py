"""시간 검증, 튜닝과 앙상블에 사용하는 공통 함수."""

import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# 중앙값 기반의 이상치에 강한 직선 추세 계산
def theil_sen_line(x, y):
    """모든 두 점 기울기의 중앙값으로 로버스트 기울기와 절편을 반환한다."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError("Theil-Sen 입력은 같은 길이의 비어 있지 않은 1차원이어야 합니다.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Theil-Sen 입력은 유한해야 합니다.")
    slopes = [
        (y[j] - y[i]) / (x[j] - x[i])
        for i, j in itertools.combinations(range(len(x)), 2)
        if x[j] != x[i]
    ]
    if not slopes:
        return 0.0, float(np.median(y))
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    return slope, intercept


# 시즌 효과와 월 효과의 가중 backfitting 분리
def fit_season_month_effects(grouped, iterations=100):
    """시즌·월별 성공률에서 전체 평균, 시즌 효과와 월 효과를 분리한다."""
    required = {"season", "game_month", "rate", "n"}
    if not isinstance(grouped, pd.DataFrame) or grouped.empty:
        raise ValueError("시즌·월 효과 입력은 비어 있지 않은 DataFrame이어야 합니다.")
    missing = sorted(required - set(grouped.columns))
    if missing:
        raise ValueError(f"시즌·월 효과 컬럼이 부족합니다: {missing}")
    seasons = sorted(grouped["season"].unique())
    months = sorted(grouped["game_month"].unique())
    season_effect = {season: 0.0 for season in seasons}
    month_effect = {month: 0.0 for month in months}
    overall = float(np.average(grouped["rate"], weights=grouped["n"]))
    for _ in range(iterations):
        for season in seasons:
            subset = grouped[grouped["season"] == season]
            residual = (
                subset["rate"].to_numpy()
                - overall
                - subset["game_month"].map(month_effect).to_numpy()
            )
            season_effect[season] = float(
                np.average(residual, weights=subset["n"].to_numpy())
            )
        for month in months:
            subset = grouped[grouped["game_month"] == month]
            residual = (
                subset["rate"].to_numpy()
                - overall
                - subset["season"].map(season_effect).to_numpy()
            )
            month_effect[month] = float(
                np.average(residual, weights=subset["n"].to_numpy())
            )
    return overall, season_effect, month_effect


# 학습 시즌만 사용하는 다음 시즌 성공률 로버스트 추정
def estimate_robust_target_rate(
    frame,
    target_year,
    target_months=tuple(range(3, 11)),
    target_column="control_success",
):
    """연도·월 효과를 분리하고 Theil-Sen 연도 추세로 미래 성공률을 추정한다."""
    required = {"season", "game_month", target_column}
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("목표 성공률 입력은 비어 있지 않은 DataFrame이어야 합니다.")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"목표 성공률 컬럼이 부족합니다: {missing}")
    grouped = (
        frame.groupby(["season", "game_month"])[target_column]
        .agg(n="size", rate="mean")
        .reset_index()
    )
    overall, season_effect, month_effect = fit_season_month_effects(grouped)
    seasons = sorted(season_effect)
    if target_year in season_effect:
        target_season_effect = season_effect[target_year]
        mode = "direct"
    else:
        slope, intercept = theil_sen_line(
            seasons,
            [season_effect[season] for season in seasons],
        )
        target_season_effect = slope * target_year + intercept
        mode = "extrap"
    month_weights = frame.groupby("game_month").size().reindex(target_months, fill_value=1.0)
    target_month_effect = float(
        np.average(
            [month_effect.get(month, 0.0) for month in target_months],
            weights=month_weights.to_numpy(),
        )
    )
    target_rate = float(np.clip(overall + target_season_effect + target_month_effect, 0, 1))
    return {"target_rate": target_rate, "mode": mode}


# 고정 logit 절편으로 맞출 수 있는 평균 확률 계산
def find_logit_offset_for_mean(probabilities, target_mean):
    """학습 예측 평균을 목표 평균에 맞추는 고정 logit 절편을 이분 탐색한다."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("offset 입력 확률은 비어 있지 않은 1차원이어야 합니다.")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("offset 입력 확률은 유한한 0~1 값이어야 합니다.")
    if not np.isscalar(target_mean) or not 0 < float(target_mean) < 1:
        raise ValueError("offset 목표 평균은 0과 1 사이 숫자여야 합니다.")
    lower, upper = -8.0, 8.0
    for _ in range(60):
        midpoint = (lower + upper) / 2
        shifted_mean = apply_logit_intercept(probabilities, midpoint).mean()
        if shifted_mean < float(target_mean):
            lower = midpoint
        else:
            upper = midpoint
    return float((lower + upper) / 2)


# 이진 분류 모델에서 정답 1에 해당하는 확률 열 선택
def positive_class_probability(model, X):
    """모델 classes_에서 값 1의 위치를 확인한 뒤 해당 확률만 반환한다."""
    if not hasattr(model, "classes_"):
        raise ValueError("모델에 classes_ 속성이 없습니다.")
    classes = np.asarray(model.classes_)
    positive_positions = np.flatnonzero(classes == 1)
    if positive_positions.size != 1:
        raise ValueError("모델 classes_에 정답 클래스 1이 정확히 하나 있어야 합니다.")
    probabilities = np.asarray(model.predict_proba(X), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != classes.size:
        raise ValueError("predict_proba 결과와 classes_ 구성이 일치하지 않습니다.")
    result = probabilities[:, int(positive_positions[0])]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("정답 클래스 1의 예측 확률이 올바르지 않습니다.")
    return result


# 여러 모델 확률의 비음수 합계 1 가중 평균 생성
def weighted_probability_ensemble(predictions_by_model, weights_by_model):
    """모델별 확률을 같은 키의 비음수 정규화 가중치로 결합한다."""
    if not predictions_by_model or set(predictions_by_model) != set(weights_by_model):
        raise ValueError("모델 예측과 가중치의 모델 구성이 같아야 합니다.")
    names = sorted(predictions_by_model)
    predictions = [np.asarray(predictions_by_model[name], dtype=float) for name in names]
    if any(values.ndim != 1 or values.size == 0 for values in predictions):
        raise ValueError("모든 모델 예측은 비어 있지 않은 1차원이어야 합니다.")
    if len({values.size for values in predictions}) != 1:
        raise ValueError("모든 모델 예측 길이가 같아야 합니다.")
    if any(not np.isfinite(values).all() for values in predictions):
        raise ValueError("모델 예측에는 유한한 값만 사용할 수 있습니다.")
    if any(np.any((values < 0) | (values > 1)) for values in predictions):
        raise ValueError("모델 예측 확률은 0~1 범위여야 합니다.")
    weights = np.asarray([weights_by_model[name] for name in names], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("앙상블 가중치는 유한한 비음수여야 합니다.")
    if not np.isclose(weights.sum(), 1.0, atol=1e-10):
        raise ValueError("앙상블 가중치 합은 1이어야 합니다.")
    return np.average(np.vstack(predictions), axis=0, weights=weights)


# 두 모델의 Brier 최소 격자 가중치 탐색
def find_best_two_model_weight(y_true, first_probability, second_probability, step=0.01):
    """첫 모델 가중치 0~1을 탐색하여 Brier가 가장 낮은 결과를 반환한다."""
    y_true = np.asarray(y_true, dtype=float)
    first_probability = np.asarray(first_probability, dtype=float)
    second_probability = np.asarray(second_probability, dtype=float)
    if y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("정답은 비어 있지 않은 1차원이어야 합니다.")
    if first_probability.shape != y_true.shape or second_probability.shape != y_true.shape:
        raise ValueError("정답과 두 모델 예측의 길이가 같아야 합니다.")
    if not np.isfinite(y_true).all() or not np.isfinite(first_probability).all() or not np.isfinite(second_probability).all():
        raise ValueError("정답과 모델 예측은 유한해야 합니다.")
    if not 0 < step <= 1:
        raise ValueError("가중치 탐색 간격은 0 초과 1 이하여야 합니다.")
    best = None
    for first_weight in np.arange(0.0, 1.0 + step / 2, step):
        first_weight = min(float(first_weight), 1.0)
        probability = first_weight * first_probability + (1 - first_weight) * second_probability
        brier = float(np.mean((probability - y_true) ** 2))
        candidate = {"first_weight": first_weight, "brier": brier}
        if best is None or (candidate["brier"], -candidate["first_weight"]) < (best["brier"], -best["first_weight"]):
            best = candidate
    return best


# 세 개 이상 모델의 Brier 최소 비음수 단체 가중치 탐색
def find_best_simplex_weights(y_true, predictions_by_model):
    """합이 1인 비음수 모델 가중치를 연속 최적화하여 Brier를 최소화한다."""
    if not predictions_by_model:
        raise ValueError("최적화할 모델 예측이 없습니다.")
    names = sorted(predictions_by_model)
    y_true = np.asarray(y_true, dtype=float)
    matrix = np.column_stack(
        [np.asarray(predictions_by_model[name], dtype=float) for name in names]
    )
    if y_true.ndim != 1 or y_true.size == 0 or matrix.shape[0] != y_true.size:
        raise ValueError("정답과 모델 예측의 행 수가 같아야 합니다.")
    if not np.isfinite(y_true).all() or not np.isfinite(matrix).all():
        raise ValueError("정답과 모델 예측은 유한해야 합니다.")
    if np.any((matrix < 0) | (matrix > 1)):
        raise ValueError("모델 예측 확률은 0~1 범위여야 합니다.")

    def objective(weights):
        residual = matrix @ weights - y_true
        return float(np.mean(residual**2))

    initial = np.full(len(names), 1 / len(names), dtype=float)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"ftol": 1e-14, "maxiter": 500},
    )
    if not result.success:
        raise ValueError(f"앙상블 가중치 최적화 실패: {result.message}")
    weights = np.clip(result.x, 0.0, 1.0)
    weights = weights / weights.sum()
    return {
        "weights": {name: float(weight) for name, weight in zip(names, weights)},
        "brier": objective(weights),
    }


# 확률 logit에 고정 기울기 1과 절편을 적용
def apply_logit_intercept(probabilities, intercept):
    """확률 순위를 유지하면서 logit 절편으로 전체 확률 수준을 이동한다."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("보정 확률은 비어 있지 않은 1차원이어야 합니다.")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("보정 전 확률은 유한한 0~1 값이어야 합니다.")
    if not np.isscalar(intercept) or not np.isfinite(float(intercept)):
        raise ValueError("logit 절편은 유한한 숫자여야 합니다.")
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped)) + float(intercept)
    return 1 / (1 + np.exp(-logits))


# 주어진 정답에 Brier가 최소인 logit 절편 탐색
def find_best_logit_intercept(y_true, probabilities, lower=-0.5, upper=0.5, step=0.001):
    """확률 순서를 바꾸지 않는 절편 후보 중 최저 Brier 설정을 반환한다."""
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if y_true.shape != probabilities.shape or y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("정답과 보정 확률은 같은 길이의 1차원이어야 합니다.")
    if not np.isfinite(y_true).all() or not np.isin(y_true, [0, 1]).all():
        raise ValueError("보정 정답은 유한한 0·1 값이어야 합니다.")
    if step <= 0 or upper < lower:
        raise ValueError("절편 탐색 범위와 간격이 올바르지 않습니다.")
    best = None
    for intercept in np.arange(lower, upper + step / 2, step):
        calibrated = apply_logit_intercept(probabilities, float(intercept))
        brier = float(np.mean((calibrated - y_true) ** 2))
        candidate = {"intercept": float(intercept), "brier": brier}
        if best is None or candidate["brier"] < best["brier"]:
            best = candidate
    return best


# 실험 설정의 동일 여부를 확인할 재현 가능한 해시 생성
def make_config_fingerprint(config):
    """JSON 변환 가능한 설정을 정렬한 뒤 SHA-256 해시로 반환한다."""
    if not isinstance(config, dict) or not config:
        raise ValueError("실험 설정은 비어 있지 않은 딕셔너리여야 합니다.")
    try:
        serialized = json.dumps(
            config,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ValueError("실험 설정은 JSON으로 변환할 수 있어야 합니다.") from error
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# Fold별 Brier의 평균·표준편차·최악값 계산
def summarize_tuning_briers(fold_briers):
    """유한한 Fold Brier 목록을 Optuna 선택용 통계로 집계한다."""
    values = np.asarray(fold_briers, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Fold Brier는 비어 있지 않은 1차원이어야 합니다.")
    if not np.isfinite(values).all():
        raise ValueError("Fold Brier에는 유한한 값만 사용할 수 있습니다.")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Fold Brier는 0~1 범위여야 합니다.")
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "worst": float(values.max()),
    }


# LightGBM 범주형 값을 학습 Fold 기준 정수 코드로 변환
def encode_categories_from_training(X_train, X_other, categorical_columns):
    """학습 Fold의 범주 목록만 사용해 두 입력을 같은 정수 코드로 변환한다."""
    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_other, pd.DataFrame):
        raise ValueError("범주형 변환 입력은 pandas DataFrame이어야 합니다.")
    if X_train.empty or X_other.empty:
        raise ValueError("범주형 변환 입력은 비어 있을 수 없습니다.")
    if X_train.columns.tolist() != X_other.columns.tolist():
        raise ValueError("학습과 비교 입력의 컬럼과 순서가 같아야 합니다.")
    categorical_columns = tuple(categorical_columns)
    missing = sorted(set(categorical_columns) - set(X_train.columns))
    if missing:
        raise ValueError(f"범주형 컬럼이 입력에 없습니다: {missing}")
    if len(set(categorical_columns)) != len(categorical_columns):
        raise ValueError("범주형 컬럼 목록에 중복 값이 있습니다.")

    encoded_train = X_train.copy()
    encoded_other = X_other.copy()
    for column in categorical_columns:
        train_values = encoded_train[column].astype("string").fillna("__MISSING__")
        other_values = encoded_other[column].astype("string").fillna("__MISSING__")
        category_to_code = {
            category: code
            for code, category in enumerate(train_values.unique())
        }
        encoded_train[column] = (
            train_values.map(category_to_code).fillna(-1).astype("int32")
        )
        encoded_other[column] = (
            other_values.map(category_to_code).fillna(-1).astype("int32")
        )
    return encoded_train, encoded_other


# 오래된 시즌의 영향은 줄이고 가장 최근 시즌을 1로 두는 학습 가중치 생성
def make_recency_weights(seasons, decay=0.75, minimum=0.25):
    """시즌 차이만큼 지수 감쇠하고 하한을 적용한 행별 가중치를 반환한다."""
    seasons = np.asarray(seasons, dtype=float)
    if seasons.ndim != 1 or seasons.size == 0:
        raise ValueError("시즌 배열은 비어 있지 않은 1차원이어야 합니다.")
    if not np.isfinite(seasons).all():
        raise ValueError("시즌 배열에는 유한한 값만 사용할 수 있습니다.")
    if isinstance(decay, bool) or not np.isscalar(decay):
        raise ValueError("decay는 0 초과 1 이하의 숫자여야 합니다.")
    if isinstance(minimum, bool) or not np.isscalar(minimum):
        raise ValueError("minimum은 0 초과 1 이하의 숫자여야 합니다.")
    decay = float(decay)
    minimum = float(minimum)
    if not np.isfinite(decay) or not 0 < decay <= 1:
        raise ValueError("decay는 0 초과 1 이하의 숫자여야 합니다.")
    if not np.isfinite(minimum) or not 0 < minimum <= 1:
        raise ValueError("minimum은 0 초과 1 이하의 숫자여야 합니다.")

    latest_season = seasons.max()
    weights = np.power(decay, latest_season - seasons)
    return np.maximum(weights, minimum)


# 여러 최근 시즌 점수를 사용자 지정 중요도로 결합
def weighted_season_score(scores_by_season, season_weights):
    """시즌별 점수와 양의 가중치를 정규화하여 가중 평균을 반환한다."""
    if not scores_by_season or not season_weights:
        raise ValueError("시즌별 점수와 가중치는 비어 있을 수 없습니다.")
    if set(scores_by_season) != set(season_weights):
        raise ValueError("시즌별 점수와 가중치의 시즌 구성이 같아야 합니다.")

    seasons = sorted(scores_by_season)
    scores = np.asarray([scores_by_season[season] for season in seasons], dtype=float)
    weights = np.asarray([season_weights[season] for season in seasons], dtype=float)
    if not np.isfinite(scores).all() or not np.isfinite(weights).all():
        raise ValueError("시즌별 점수와 가중치는 유한한 숫자여야 합니다.")
    if np.any(weights <= 0):
        raise ValueError("시즌 가중치는 0보다 커야 합니다.")
    return float(np.average(scores, weights=weights))


# 모델 확률을 기준 확률 방향으로 보수적으로 축소
def shrink_probabilities(predictions, base_probability, alpha):
    """alpha 비율만큼 모델 확률을 유지한 보정 확률을 반환한다."""
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim != 1 or predictions.size == 0:
        raise ValueError("예측 확률은 비어 있지 않은 1차원이어야 합니다.")
    if not np.isfinite(predictions).all():
        raise ValueError("예측 확률에는 유한한 값만 사용할 수 있습니다.")
    if np.any((predictions < 0) | (predictions > 1)):
        raise ValueError("예측 확률은 0~1 범위여야 합니다.")
    if isinstance(base_probability, bool) or not np.isscalar(base_probability):
        raise ValueError("기준 확률은 0~1 범위의 숫자여야 합니다.")
    if isinstance(alpha, bool) or not np.isscalar(alpha):
        raise ValueError("alpha는 0~1 범위의 숫자여야 합니다.")
    base_probability = float(base_probability)
    alpha = float(alpha)
    if not np.isfinite(base_probability) or not 0 <= base_probability <= 1:
        raise ValueError("기준 확률은 0~1 범위의 숫자여야 합니다.")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha는 0~1 범위의 숫자여야 합니다.")
    return base_probability + alpha * (predictions - base_probability)


# 시간 분할에 필요한 시즌 컬럼과 행 순서 검증
def validate_temporal_data(df):
    """시즌 값의 누락과 데이터의 시간 오름차순을 검증한다."""
    if "season" not in df.columns:
        raise ValueError("시간 분할에 필요한 season 컬럼이 없습니다.")
    if df["season"].isna().any():
        raise ValueError("season 컬럼에 누락 값이 있습니다.")
    if not df["season"].is_monotonic_increasing:
        raise ValueError("데이터가 season 오름차순으로 정렬되어 있지 않습니다.")
    return True


# 검증 시즌보다 과거만 사용하는 확장형 시간 Fold 생성
def make_temporal_folds(df, valid_seasons=(2021, 2022, 2023)):
    """각 검증 시즌보다 과거인 행만 학습에 사용하는 expanding Fold를 생성한다."""
    validate_temporal_data(df)
    valid_seasons = tuple(valid_seasons)
    if not valid_seasons:
        raise ValueError("검증 시즌은 하나 이상이어야 합니다.")
    if len(set(valid_seasons)) != len(valid_seasons):
        raise ValueError("검증 시즌에 중복 값이 있습니다.")
    if list(valid_seasons) != sorted(valid_seasons):
        raise ValueError("검증 시즌은 오름차순이어야 합니다.")
    available = set(df["season"].unique())
    folds = []
    for season in valid_seasons:
        if season not in available:
            raise ValueError(f"검증 시즌 {season}이 데이터에 없습니다.")
        train_idx = np.flatnonzero((df["season"] < season).to_numpy())
        valid_idx = np.flatnonzero((df["season"] == season).to_numpy())
        if train_idx.size == 0 or valid_idx.size == 0:
            raise ValueError(f"시즌 {season}의 시간 Fold가 비어 있습니다.")
        if df.iloc[train_idx]["season"].max() >= df.iloc[valid_idx]["season"].min():
            raise ValueError(f"시즌 {season} Fold의 학습 데이터에 미래 정보가 있습니다.")
        folds.append((train_idx, valid_idx))
    return folds


# 지정 시즌 기준 학습·홀드아웃 데이터 분리
def time_holdout_split(df, valid_season=2024):
    """지정 시즌은 홀드아웃으로, 이전 시즌은 학습 데이터로 분리한다."""
    validate_temporal_data(df)
    if valid_season not in set(df["season"].unique()):
        raise ValueError(f"홀드아웃 시즌 {valid_season}이 데이터에 없습니다.")
    train_part = df.loc[df["season"] < valid_season].copy()
    valid_part = df.loc[df["season"] == valid_season].copy()
    if train_part.empty or valid_part.empty:
        raise ValueError("시간 분할 결과가 비어 있습니다.")
    if train_part["season"].max() >= valid_part["season"].min():
        raise ValueError("홀드아웃 학습 데이터에 검증 시즌 이후 정보가 있습니다.")
    return train_part, valid_part


# 두 모델 예측과 앙상블 가중치 검증
def validate_blend_inputs(catboost_pred, lightgbm_pred, catboost_weight):
    """두 예측의 차원·길이·유한성·확률 범위와 가중치를 검증한다."""
    catboost_pred = np.asarray(catboost_pred, dtype=float)
    lightgbm_pred = np.asarray(lightgbm_pred, dtype=float)
    if catboost_pred.ndim != 1 or lightgbm_pred.ndim != 1:
        raise ValueError("앙상블 예측값은 1차원이어야 합니다.")
    if catboost_pred.size == 0 or lightgbm_pred.size == 0:
        raise ValueError("앙상블 예측값은 비어 있을 수 없습니다.")
    if catboost_pred.size != lightgbm_pred.size:
        raise ValueError("앙상블할 두 예측값의 길이가 같아야 합니다.")
    if not np.isfinite(catboost_pred).all() or not np.isfinite(lightgbm_pred).all():
        raise ValueError("앙상블 예측값에 NaN 또는 무한대가 있습니다.")
    if not np.all((0 <= catboost_pred) & (catboost_pred <= 1)) or not np.all((0 <= lightgbm_pred) & (lightgbm_pred <= 1)):
        raise ValueError("앙상블 예측 확률은 0~1 범위여야 합니다.")
    if isinstance(catboost_weight, bool) or not np.isscalar(catboost_weight):
        raise ValueError("앙상블 가중치는 숫자여야 합니다.")
    try:
        catboost_weight = float(catboost_weight)
    except (TypeError, ValueError) as error:
        raise ValueError("앙상블 가중치는 숫자여야 합니다.") from error
    if not np.isfinite(catboost_weight) or not 0 <= catboost_weight <= 1:
        raise ValueError("앙상블 가중치는 0~1이어야 합니다.")
    return catboost_pred, lightgbm_pred, catboost_weight


# CatBoost와 LightGBM 예측의 가중 평균 생성
def blend_predictions(catboost_pred, lightgbm_pred, catboost_weight=0.5):
    """CatBoost 가중치와 나머지 LightGBM 가중치로 예측을 결합한다."""
    catboost_pred, lightgbm_pred, catboost_weight = validate_blend_inputs(
        catboost_pred, lightgbm_pred, catboost_weight)
    return catboost_weight * catboost_pred + (1 - catboost_weight) * lightgbm_pred
