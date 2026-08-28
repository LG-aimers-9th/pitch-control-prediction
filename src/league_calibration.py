"""행 독립적인 R/F 리그 확률 간격 보정 도구."""

from __future__ import annotations

import numpy as np


def mean_preserving_league_shifts(
    observed_gap,
    predicted_gap,
    futures_share,
    shrinkage=0.75,
):
    """기준 리그 비중에서 평균을 보존하며 R-F 간격을 축소 보정한다.

    반환값은 확률 공간의 고정 가산값 ``(regular_shift, futures_shift)``다.
    모든 입력은 학습 데이터에서 사전에 확정해야 하며 평가 데이터 집계값을
    사용해서는 안 된다.
    """
    values = np.asarray(
        [observed_gap, predicted_gap, futures_share, shrinkage], dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("리그 보정 입력은 모두 유한해야 합니다.")
    if not 0.0 < float(futures_share) < 1.0:
        raise ValueError("F리그 비중은 0과 1 사이여야 합니다.")
    if not 0.0 <= float(shrinkage) <= 1.0:
        raise ValueError("축소 계수는 0과 1 사이여야 합니다.")

    gap_change = float(shrinkage) * (float(observed_gap) - float(predicted_gap))
    regular_share = 1.0 - float(futures_share)
    regular_shift = float(futures_share) * gap_change
    futures_shift = -regular_share * gap_change
    return regular_shift, futures_shift


def apply_fixed_league_shifts(
    probabilities,
    game_type,
    regular_shift,
    futures_shift,
    regular_value="R",
    futures_value="F",
):
    """각 행의 리그 값만 보고 사전 확정된 보정값을 적용한다."""
    probabilities = np.asarray(probabilities, dtype=float)
    game_type = np.asarray(game_type)
    if probabilities.ndim != 1 or game_type.ndim != 1:
        raise ValueError("확률과 리그 값은 1차원이어야 합니다.")
    if probabilities.size == 0 or probabilities.size != game_type.size:
        raise ValueError("확률과 리그 값은 같은 길이의 비어 있지 않은 배열이어야 합니다.")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("확률은 유한한 0~1 값이어야 합니다.")
    if not np.isfinite([regular_shift, futures_shift]).all():
        raise ValueError("리그별 보정값은 유한해야 합니다.")

    regular = game_type == regular_value
    futures = game_type == futures_value
    if not np.all(regular | futures):
        unknown = np.unique(game_type[~(regular | futures)]).tolist()
        raise ValueError(f"알 수 없는 game_type 값입니다: {unknown}")
    shifts = np.where(regular, float(regular_shift), float(futures_shift))
    return np.clip(probabilities + shifts, 0.001, 0.999)
