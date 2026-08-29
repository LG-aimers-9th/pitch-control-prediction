"""V14 위에 저용량 Factorization Machine 앙상블을 검증한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SRC = Path.home() / "Downloads" / "LG_Aimers" / "work" / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from common_fe import CATS, ID, TGT, add_fe  # noqa: E402
from exp33_multitask_nn import calibrate, prep_v11, run_cat, score  # noqa: E402


RESULT_PATH = PROJECT_ROOT / "outputs" / "issue25_factorization_challenger.json"
RANK = 8
EPOCHS = 2
BATCH_SIZE = 32768
LEARNING_RATE = 0.05
L2_LINEAR = 2e-4
L2_FACTOR = 5e-4
BLEND_WEIGHTS = (0.05, 0.10, 0.15, 0.20, 0.25)
NUMERIC_COLUMNS = [
    "season",
    "game_month",
    "inning",
    "balls_before",
    "strikes_before",
    "outs_before",
    "score_diff_pitcher_team",
    "li",
    "asof_pitcher_success_rate",
    "asof_pitcher_middle_rate",
    "asof_pitcher_reverse_rate",
    "asof_pitcher_prev1_game_success_rate",
    "asof_pitcher_prev3_game_success_rate",
    "asof_pitcher_prev5_game_success_rate",
    "asof_batter_success_rate",
    "p_in_success",
    "p_log_in_n",
    "p_lag1_success",
    "p_trend",
    "p_vol",
    "b_in_success",
    "b_log_in_n",
    "b_lag1_success",
    "p_int_bh",
]


def build_sparse_design(train, valid):
    """학습 범주만으로 one-hot하고 수치형을 표준화해 CSR 행렬을 만든다."""
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    train_cat = encoder.fit_transform(train[CATS].astype(str))
    valid_cat = encoder.transform(valid[CATS].astype(str))
    train_num = train[NUMERIC_COLUMNS].to_numpy(np.float32)
    valid_num = valid[NUMERIC_COLUMNS].to_numpy(np.float32)
    mean = np.nanmean(train_num, axis=0)
    scale = np.nanstd(train_num, axis=0)
    mean[~np.isfinite(mean)] = 0.0
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    train_num = np.nan_to_num((train_num - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    valid_num = np.nan_to_num((valid_num - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    train_num = np.clip(train_num, -5.0, 5.0)
    valid_num = np.clip(valid_num, -5.0, 5.0)
    return (
        sparse.hstack([train_cat, sparse.csr_matrix(train_num)], format="csr"),
        sparse.hstack([valid_cat, sparse.csr_matrix(valid_num)], format="csr"),
    )


class FactorizationMachine:
    """이진 logloss용 저차원 2차 Factorization Machine."""

    def __init__(self, rank=RANK, seed=42):
        self.rank = int(rank)
        self.seed = int(seed)

    def _logit(self, matrix):
        linear = self.bias + matrix @ self.linear
        projected = matrix @ self.factor
        squared = matrix.multiply(matrix) @ (self.factor * self.factor)
        interaction = 0.5 * np.sum(projected * projected - squared, axis=1)
        return np.asarray(linear).ravel() + interaction

    def fit(self, matrix, target, epochs=EPOCHS):
        matrix = sparse.csr_matrix(matrix, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        n_rows, n_features = matrix.shape
        self.bias = float(np.log(target.mean() / (1.0 - target.mean())))
        self.linear = np.zeros(n_features, dtype=np.float32)
        self.factor = rng.normal(0.0, 0.01, size=(n_features, self.rank)).astype(np.float32)
        acc_linear = np.full(n_features, 1e-6, dtype=np.float32)
        acc_factor = np.full((n_features, self.rank), 1e-6, dtype=np.float32)
        acc_bias = 1e-6
        for epoch in range(int(epochs)):
            order = rng.permutation(n_rows)
            total_loss = 0.0
            for start in range(0, n_rows, BATCH_SIZE):
                indices = order[start : start + BATCH_SIZE]
                batch = matrix[indices]
                y = target[indices]
                logits = self._logit(batch)
                probability = expit(np.clip(logits, -20.0, 20.0))
                error = probability - y
                size = max(len(indices), 1)
                grad_bias = float(error.mean())
                grad_linear = np.asarray(batch.T @ error).ravel() / size
                grad_linear += L2_LINEAR * self.linear
                projected = batch @ self.factor
                first = batch.T @ (error[:, None] * projected) / size
                weighted_square = batch.multiply(batch).T @ error / size
                grad_factor = np.asarray(first) - weighted_square[:, None] * self.factor
                grad_factor += L2_FACTOR * self.factor
                acc_bias += grad_bias * grad_bias
                acc_linear += grad_linear * grad_linear
                acc_factor += grad_factor * grad_factor
                self.bias -= LEARNING_RATE * grad_bias / np.sqrt(acc_bias)
                self.linear -= LEARNING_RATE * grad_linear / np.sqrt(acc_linear)
                self.factor -= LEARNING_RATE * grad_factor / np.sqrt(acc_factor)
                total_loss += float(
                    -np.sum(y * np.log(probability + 1e-7) + (1 - y) * np.log(1 - probability + 1e-7))
                )
            print(f"    FM epoch {epoch + 1}/{epochs} loss={total_loss / n_rows:.6f}", flush=True)
        return self

    def predict_proba(self, matrix):
        return expit(np.clip(self._logit(sparse.csr_matrix(matrix)), -20.0, 20.0))


def main():
    started = time.time()
    frame = add_fe(pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig"))
    folds = [
        ("2023_full", frame["season"] < 2023, frame["season"] == 2023, 2023, "R"),
        ("2024_full", frame["season"] < 2024, frame["season"] == 2024, 2024, "full"),
    ]
    results = {}
    for name, train_mask, valid_mask, target_year, mode in folds:
        print(f"\n== {name}", flush=True)
        train, valid = prep_v11(frame, train_mask, valid_mask, target_year)
        features = [column for column in train.columns if column not in (ID, TGT)]
        cat_train, cat_valid = run_cat(train, valid, features)
        design_train, design_valid = build_sparse_design(train, valid)
        model = FactorizationMachine().fit(design_train, train[TGT].to_numpy())
        fm_train = model.predict_proba(design_train)
        fm_valid = model.predict_proba(design_valid)
        y = valid[TGT].to_numpy()
        mask = (valid["game_type"].to_numpy() == 0) if mode == "R" else np.ones(len(valid), bool)
        r_gate = valid["game_type"].to_numpy() == 0
        cat_probability = calibrate(train, cat_train, cat_valid, target_year)
        fm_probability = calibrate(train, fm_train, fm_valid, target_year)
        cat_score = score(y[mask], cat_probability[mask])
        row = {
            "cat_score": cat_score,
            "fm_score": score(y[mask], fm_probability[mask]),
            "weights": {},
        }
        for weight in BLEND_WEIGHTS:
            # 공개 LB에서 F리그 분포가 시간 fold와 달랐으므로 FM은 R에만 적용한다.
            probability = cat_probability.copy()
            probability[r_gate] = ((1.0 - weight) * cat_probability[r_gate]
                                   + weight * fm_probability[r_gate])
            blend_score = score(y[mask], probability[mask])
            row["weights"][str(weight)] = {
                "score": blend_score,
                "gain": blend_score - cat_score,
            }
            print(f"  w={weight:.2f} gain={blend_score - cat_score:+.2f}", flush=True)
        results[name] = row
    payload = {
        "rank": RANK,
        "epochs": EPOCHS,
        "numeric_columns": NUMERIC_COLUMNS,
        "results": results,
        "elapsed_seconds": time.time() - started,
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
