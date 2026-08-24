"""시간 검증과 앙상블에 사용하는 공통 함수."""

import numpy as np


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
