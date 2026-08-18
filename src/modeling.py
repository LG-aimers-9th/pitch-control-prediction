"""시간 검증, 모델 생성, Optuna objective와 앙상블 공통 함수."""

import numpy as np


def make_temporal_folds(df, valid_seasons=(2021, 2022, 2023)):
    """각 검증 시즌보다 과거인 행만 학습에 사용하는 expanding folds."""
    folds = []
    for season in valid_seasons:
        train_idx = np.flatnonzero((df["season"] < season).to_numpy())
        valid_idx = np.flatnonzero((df["season"] == season).to_numpy())
        if len(train_idx) == 0 or len(valid_idx) == 0:
            raise ValueError(f"시즌 {season}의 시간 Fold가 비어 있습니다.")
        folds.append((train_idx, valid_idx))
    return folds


def time_holdout_split(df, valid_season=2024):
    train_part = df.loc[df["season"] < valid_season].copy()
    valid_part = df.loc[df["season"] == valid_season].copy()
    if train_part.empty or valid_part.empty:
        raise ValueError("시간 분할 결과가 비어 있습니다.")
    return train_part, valid_part


def blend_predictions(catboost_pred, lightgbm_pred, catboost_weight=0.5):
    if not 0 <= catboost_weight <= 1:
        raise ValueError("앙상블 가중치는 0~1이어야 합니다.")
    return (
        catboost_weight * np.asarray(catboost_pred)
        + (1.0 - catboost_weight) * np.asarray(lightgbm_pred)
    )
