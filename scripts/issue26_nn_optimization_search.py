"""V16: 조기종료·정규화·피처 교차를 적용한 NN 후보를 시간 fold로 검증한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SRC = Path.home() / "Downloads" / "LG_Aimers" / "work" / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from common_fe import CATS, ID, TGT, add_fe, recover_aux_labels  # noqa: E402
from exp33_multitask_nn import AUX, calibrate, prep_v11, run_cat, score  # noqa: E402


RESULT_PATH = PROJECT_ROOT / "outputs" / "issue26_nn_optimization_search.json"
BATCH_SIZE = 8192
CHECKPOINT_EPOCHS = (2, 3)
ENGINEERED_COLUMNS = [
    "p_recent_accel",
    "p_medium_accel",
    "p_recent_spread",
    "p_in_reliability",
    "b_in_reliability",
    "p_reliable_form",
    "b_reliable_form",
    "p_b_current_gap",
    "p_b_lag_gap",
    "count_pressure",
    "count_x_p_form",
    "li_x_p_form",
    "p_int_x_reliability",
]


def add_nn_features(frame):
    """행 자체와 train 고정 피처만으로 NN이 학습하기 쉬운 교차값을 만든다."""
    frame = frame.copy()
    frame["p_recent_accel"] = (
        frame["asof_pitcher_prev1_game_success_rate"]
        - frame["asof_pitcher_prev3_game_success_rate"]
    )
    frame["p_medium_accel"] = (
        frame["asof_pitcher_prev3_game_success_rate"]
        - frame["asof_pitcher_prev5_game_success_rate"]
    )
    frame["p_recent_spread"] = (
        frame["asof_pitcher_prev1_game_success_rate"]
        - frame["asof_pitcher_prev5_game_success_rate"]
    ).abs()
    frame["p_in_reliability"] = frame["p_in_n"] / (frame["p_in_n"] + 50.0)
    frame["b_in_reliability"] = frame["b_in_n"] / (frame["b_in_n"] + 50.0)
    frame["p_reliable_form"] = (
        frame["p_in_reliability"] * frame["p_in_success"]
        + (1.0 - frame["p_in_reliability"]) * frame["p_lag1_success"]
    )
    frame["b_reliable_form"] = (
        frame["b_in_reliability"] * frame["b_in_success"]
        + (1.0 - frame["b_in_reliability"]) * frame["b_lag1_success"]
    )
    frame["p_b_current_gap"] = frame["p_reliable_form"] - frame["b_reliable_form"]
    frame["p_b_lag_gap"] = frame["p_lag1_success"] - frame["b_lag1_success"]
    frame["count_pressure"] = (
        frame["balls_before"] - frame["strikes_before"]
    ).astype(np.float32)
    centered_form = frame["p_reliable_form"] - 0.5
    frame["count_x_p_form"] = frame["count_pressure"] * centered_form
    frame["li_x_p_form"] = np.log1p(frame["li"].clip(lower=0)) * centered_form
    frame["p_int_x_reliability"] = frame["p_int_bh"] * frame["p_in_reliability"]
    return frame


def run_nn_checkpoints(train, valid, features, config, seed=1):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    numeric_columns = [column for column in features if column not in CATS]
    codes_train, codes_valid, sizes = [], [], []
    for column in CATS:
        unique = pd.Index(sorted(train[column].unique()))
        mapping = {value: index + 1 for index, value in enumerate(unique)}
        codes_train.append(train[column].map(mapping).fillna(0).to_numpy(np.int64))
        codes_valid.append(valid[column].map(mapping).fillna(0).to_numpy(np.int64))
        sizes.append(len(unique) + 1)
    cat_train = np.stack(codes_train, axis=1)
    cat_valid = np.stack(codes_valid, axis=1)
    num_train = train[numeric_columns].to_numpy(np.float32)
    num_valid = valid[numeric_columns].to_numpy(np.float32)
    mean = np.nanmean(num_train, axis=0)
    scale = np.nanstd(num_train, axis=0)
    mean[~np.isfinite(mean)] = 0.0
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    num_train = np.nan_to_num((num_train - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    num_valid = np.nan_to_num((num_valid - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    target = train[TGT].to_numpy(np.float32)
    auxiliary = train[AUX].to_numpy(np.float32)
    auxiliary_mask = (~np.isnan(auxiliary)).astype(np.float32)
    auxiliary = np.nan_to_num(auxiliary)

    player_dim = config["player_dim"]
    dimensions = [
        player_dim if c in ("pitcher_id", "batter_id")
        else 4 if c in ("pitcher_team_id", "batter_team_id")
        else 3
        for c in CATS
    ]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.ModuleList(
                [nn.Embedding(size, dim) for size, dim in zip(sizes, dimensions)]
            )
            input_dim = sum(dimensions) + len(numeric_columns)
            self.bn0 = nn.BatchNorm1d(input_dim)
            self.fc1 = nn.Linear(input_dim, 256)
            self.bn1 = nn.BatchNorm1d(256)
            self.fc2 = nn.Linear(256, 128)
            self.fc3 = nn.Linear(128, 1 + len(AUX))
            self.dropout = nn.Dropout(config["dropout"])
            self.embedding_dropout = nn.Dropout(config["embedding_dropout"])

        def forward(self, categorical, numeric):
            embedded = [
                self.embedding_dropout(layer(categorical[:, index]))
                for index, layer in enumerate(self.embeddings)
            ]
            hidden = self.bn0(torch.cat(embedded + [numeric], dim=1))
            hidden = self.dropout(torch.relu(self.fc1(hidden)))
            hidden = self.dropout(torch.relu(self.fc2(self.bn1(hidden))))
            return self.fc3(hidden)

    model = Net().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(CHECKPOINT_EPOCHS), eta_min=config["learning_rate"] * 0.15
    )
    binary_loss = nn.BCEWithLogitsLoss()
    element_loss = nn.BCEWithLogitsLoss(reduction="none")
    tensor_cat = torch.from_numpy(cat_train)
    tensor_num = torch.from_numpy(num_train)
    tensor_target = torch.from_numpy(target)
    tensor_aux = torch.from_numpy(auxiliary)
    tensor_mask = torch.from_numpy(auxiliary_mask)
    checkpoints = {}

    def predict(cat_values, num_values):
        model.eval()
        output = []
        with torch.no_grad():
            for start in range(0, len(num_values), 32768):
                end = start + 32768
                logits = model(
                    torch.from_numpy(cat_values[start:end]).to(device),
                    torch.from_numpy(num_values[start:end]).to(device),
                )[:, 0]
                output.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(output).astype(np.float64)

    for epoch in range(1, max(CHECKPOINT_EPOCHS) + 1):
        model.train()
        permutation = torch.randperm(len(target))
        total_loss = 0.0
        for start in range(0, len(target), BATCH_SIZE):
            indices = permutation[start : start + BATCH_SIZE]
            if len(indices) < 2:
                continue
            categorical = tensor_cat[indices].to(device)
            numeric = tensor_num[indices].to(device)
            if config["numeric_noise"] > 0:
                numeric = numeric + config["numeric_noise"] * torch.randn_like(numeric)
            y = tensor_target[indices].to(device)
            optimizer.zero_grad()
            logits = model(categorical, numeric)
            loss = binary_loss(logits[:, 0], y)
            aux = tensor_aux[indices].to(device)
            mask = tensor_mask[indices].to(device)
            loss = loss + 0.3 * (element_loss(logits[:, 1:], aux) * mask).sum() / mask.sum().clamp(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(indices)
        scheduler.step()
        print(f"      {config['name']} ep{epoch} loss={total_loss / len(target):.6f}", flush=True)
        if epoch in CHECKPOINT_EPOCHS:
            checkpoints[epoch] = (
                predict(cat_train, num_train),
                predict(cat_valid, num_valid),
            )
    return checkpoints


CONFIGS = {
    "early": {
        "name": "early",
        "player_dim": 16,
        "dropout": 0.20,
        "embedding_dropout": 0.0,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "numeric_noise": 0.0,
        "engineered": False,
    },
    "regularized": {
        "name": "regularized",
        "player_dim": 8,
        "dropout": 0.30,
        "embedding_dropout": 0.15,
        "learning_rate": 8e-4,
        "weight_decay": 2e-4,
        "numeric_noise": 0.015,
        "engineered": True,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=None)
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS))
    args = parser.parse_args()
    started = time.time()
    frame = add_fe(pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig"))
    frame = pd.concat([frame, recover_aux_labels(frame)], axis=1)
    season, month = frame["season"], frame["game_month"]
    folds = [
        ("2024_full", season < 2024, season == 2024, 2024, "full"),
        ("2023_full", season < 2023, season == 2023, 2023, "R"),
        (
            "2024_07_10",
            (season < 2024) | ((season == 2024) & (month <= 6)),
            (season == 2024) & (month >= 7),
            2024,
            "full",
        ),
        (
            "2023_07_10",
            (season < 2023) | ((season == 2023) & (month <= 6)),
            (season == 2023) & (month >= 7),
            2023,
            "R",
        ),
    ]
    if args.folds:
        folds = [fold for fold in folds if fold[0] in args.folds]
    results = {}
    for fold_name, train_mask, valid_mask, target_year, mode in folds:
        print(f"\n== {fold_name}", flush=True)
        train, valid = prep_v11(frame, train_mask, valid_mask, target_year)
        base_features = [
            column for column in train.columns
            if column not in (ID, TGT) and not column.startswith("y_")
        ]
        cache_path = PROJECT_ROOT / "outputs" / f"issue26_cat_{fold_name}.npz"
        if cache_path.exists():
            cached = np.load(cache_path)
            if len(cached["train"]) == len(train) and len(cached["valid"]) == len(valid):
                cat_train, cat_valid = cached["train"], cached["valid"]
            else:
                cache_path.unlink()
                cat_train, cat_valid = run_cat(train, valid, base_features)
                np.savez_compressed(cache_path, train=cat_train, valid=cat_valid)
        else:
            cat_train, cat_valid = run_cat(train, valid, base_features)
            np.savez_compressed(cache_path, train=cat_train, valid=cat_valid)
        cat_probability = calibrate(train, cat_train, cat_valid, target_year)
        y = valid[TGT].to_numpy()
        mask = valid["game_type"].to_numpy() == 0 if mode == "R" else np.ones(len(valid), bool)
        cat_score = score(y[mask], cat_probability[mask])
        row = {"cat_score": cat_score, "configs": {}}
        print(f"  cat={cat_score:.2f}", flush=True)
        for config_name in args.configs:
            config = CONFIGS[config_name]
            train_nn, valid_nn = train, valid
            features = base_features
            if config["engineered"]:
                train_nn, valid_nn = add_nn_features(train), add_nn_features(valid)
                features = base_features + ENGINEERED_COLUMNS
            predictions = run_nn_checkpoints(train_nn, valid_nn, features, config)
            candidates = {f"ep{epoch}": value for epoch, value in predictions.items()}
            candidates["snapshot23"] = (
                0.5 * (predictions[2][0] + predictions[3][0]),
                0.5 * (predictions[2][1] + predictions[3][1]),
            )
            config_result = {}
            for candidate_name, (nn_train, nn_valid) in candidates.items():
                nn_probability = calibrate(train, nn_train, nn_valid, target_year)
                nn_score = score(y[mask], nn_probability[mask])
                blends = {}
                for weight in (0.20, 0.25, 0.30):
                    blend_train = (1.0 - weight) * cat_train + weight * nn_train
                    blend_valid = (1.0 - weight) * cat_valid + weight * nn_valid
                    probability = calibrate(train, blend_train, blend_valid, target_year)
                    value = score(y[mask], probability[mask])
                    blends[str(weight)] = {"score": value, "gain": value - cat_score}
                config_result[candidate_name] = {"nn_score": nn_score, "blends": blends}
                print(
                    f"  {config_name}/{candidate_name}: nn={nn_score:.1f} "
                    + " ".join(f"w{w}={v['gain']:+.1f}" for w, v in blends.items()),
                    flush=True,
                )
            row["configs"][config_name] = config_result
        results[fold_name] = row
    payload = {"results": results, "configs": CONFIGS, "elapsed_seconds": time.time() - started}
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
