"""대회 평가 지표."""

import numpy as np


def brier_score(y_true, y_prob):
    """예측 확률과 이진 정답 사이의 평균제곱오차."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return float(np.mean((y_prob - y_true) ** 2))


def brier_skill_score(y_true, y_prob):
    """DACON 공식 산식의 Brier Skill Score."""
    y_true = np.asarray(y_true, dtype=float)
    reference_rate = float(np.mean(y_true))
    reference_brier = reference_rate * (1.0 - reference_rate)
    if reference_brier == 0:
        raise ValueError("정답이 하나의 클래스뿐이라 기준 Brier Score가 0입니다.")
    score = 100000.0 * (1.0 - brier_score(y_true, y_prob) / reference_brier)
    return max(0.0, float(score))
