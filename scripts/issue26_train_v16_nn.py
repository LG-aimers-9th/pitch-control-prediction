"""V16 production: 3-epoch AdamW 정규화 NN 5개를 NumPy 가중치로 export한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SRC = Path.home() / "Downloads" / "LG_Aimers" / "work" / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from common_fe import (  # noqa: E402
    CATS, ID, TGT, add_career_profile, add_fe, add_inseason_all, add_interact_train,
    build_cum_tables, build_interact_by_season, build_prior_tables,
    inseason_global_priors, recover_aux_labels,
)
from exp33_multitask_nn import AUX  # noqa: E402
from issue26_nn_optimization_search import ENGINEERED_COLUMNS, add_nn_features  # noqa: E402


OUT = PROJECT_ROOT / "outputs" / "issue26_v16_nn"
SEEDS = (1, 2, 3, 4, 5)
EPOCHS = 3
BATCH_SIZE = 8192
PLAYER_DIM = 8
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 2e-4
DROPOUT = 0.30
EMBEDDING_DROPOUT = 0.15
NUMERIC_NOISE = 0.015


def prepare_frame():
    frame = add_fe(pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig"))
    frame = pd.concat([frame, recover_aux_labels(frame)], axis=1)
    priors = inseason_global_priors(frame)
    frame = add_inseason_all(
        frame, build_prior_tables(frame, by_season=True), priors, by_season=True
    )
    frame = add_career_profile(
        frame, build_cum_tables(frame, target_season=int(frame["season"].max()) + 1), priors
    )
    frame = add_interact_train(frame, build_interact_by_season(frame, ["bh"]), ["bh"])
    return add_nn_features(frame)


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    frame = prepare_frame()
    features = [c for c in frame if c not in (ID, TGT) and not c.startswith("y_")]
    numeric_columns = [c for c in features if c not in CATS]
    maps, sizes, codes = [], [], []
    for column in CATS:
        unique = pd.Index(sorted(frame[column].unique()))
        mapping = {int(value): index + 1 for index, value in enumerate(unique)}
        maps.append(mapping)
        sizes.append(len(unique) + 1)
        codes.append(frame[column].map(mapping).fillna(0).to_numpy(np.int64))
    categorical = np.stack(codes, axis=1)
    numeric = frame[numeric_columns].to_numpy(np.float32)
    mean = np.nanmean(numeric, axis=0)
    scale = np.nanstd(numeric, axis=0)
    mean[~np.isfinite(mean)] = 0.0
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    numeric = np.nan_to_num((numeric - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    target = frame[TGT].to_numpy(np.float32)
    auxiliary = frame[AUX].to_numpy(np.float32)
    auxiliary_mask = (~np.isnan(auxiliary)).astype(np.float32)
    auxiliary = np.nan_to_num(auxiliary)
    dimensions = [
        PLAYER_DIM if c in ("pitcher_id", "batter_id")
        else 4 if c in ("pitcher_team_id", "batter_team_id")
        else 3
        for c in CATS
    ]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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
            self.dropout = nn.Dropout(DROPOUT)
            self.embedding_dropout = nn.Dropout(EMBEDDING_DROPOUT)

        def forward(self, cat, num):
            embedded = [
                self.embedding_dropout(layer(cat[:, index]))
                for index, layer in enumerate(self.embeddings)
            ]
            hidden = self.bn0(torch.cat(embedded + [num], dim=1))
            hidden = self.dropout(torch.relu(self.fc1(hidden)))
            hidden = self.dropout(torch.relu(self.fc2(self.bn1(hidden))))
            return self.fc3(hidden)

    tensor_cat = torch.from_numpy(categorical)
    tensor_num = torch.from_numpy(numeric)
    tensor_target = torch.from_numpy(target)
    tensor_aux = torch.from_numpy(auxiliary)
    tensor_mask = torch.from_numpy(auxiliary_mask)
    last_weights = None
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = Net().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=LEARNING_RATE * 0.15
        )
        binary_loss = nn.BCEWithLogitsLoss()
        element_loss = nn.BCEWithLogitsLoss(reduction="none")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            permutation = torch.randperm(len(target))
            total = 0.0
            for start in range(0, len(target), BATCH_SIZE):
                indices = permutation[start : start + BATCH_SIZE]
                if len(indices) < 2:
                    continue
                cat = tensor_cat[indices].to(device)
                num = tensor_num[indices].to(device)
                num = num + NUMERIC_NOISE * torch.randn_like(num)
                y = tensor_target[indices].to(device)
                optimizer.zero_grad()
                logits = model(cat, num)
                loss = binary_loss(logits[:, 0], y)
                aux = tensor_aux[indices].to(device)
                mask = tensor_mask[indices].to(device)
                loss = loss + 0.3 * (element_loss(logits[:, 1:], aux) * mask).sum() / mask.sum().clamp(1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                total += float(loss.detach().cpu()) * len(indices)
            scheduler.step()
            print(f"seed={seed} epoch={epoch} loss={total/len(target):.6f}", flush=True)

        model.eval().cpu()
        weights = {}
        for index, embedding in enumerate(model.embeddings):
            weights[f"emb_{index}"] = embedding.weight.detach().numpy().astype(np.float32)
        for name, batch_norm in (("bn0", model.bn0), ("bn1", model.bn1)):
            weights[f"{name}_mean"] = batch_norm.running_mean.numpy().astype(np.float32)
            weights[f"{name}_var"] = batch_norm.running_var.numpy().astype(np.float32)
            weights[f"{name}_w"] = batch_norm.weight.detach().numpy().astype(np.float32)
            weights[f"{name}_b"] = batch_norm.bias.detach().numpy().astype(np.float32)
            weights[f"{name}_eps"] = np.float32(batch_norm.eps)
        for name, linear in (("fc1", model.fc1), ("fc2", model.fc2), ("fc3", model.fc3)):
            weights[f"{name}_w"] = linear.weight.detach().numpy().astype(np.float32)
            weights[f"{name}_b"] = linear.bias.detach().numpy().astype(np.float32)
        weights["num_mu"] = mean.astype(np.float32)
        weights["num_sd"] = scale.astype(np.float32)
        np.savez_compressed(OUT / f"nn_s{seed}.npz", **weights)
        last_weights = weights

    (OUT / "nn_seeds.json").write_text(json.dumps({"seeds": list(SEEDS)}), encoding="utf-8")
    metadata = {
        "cats": list(CATS),
        "num_cols": numeric_columns,
        "emb_dims": dimensions,
        "cat_maps": {
            column: {str(key): value for key, value in mapping.items()}
            for column, mapping in zip(CATS, maps)
        },
        "v16": {
            "epochs": EPOCHS,
            "optimizer": "AdamW+cosine",
            "player_dim": PLAYER_DIM,
            "dropout": DROPOUT,
            "embedding_dropout": EMBEDDING_DROPOUT,
            "weight_decay": WEIGHT_DECAY,
            "numeric_noise": NUMERIC_NOISE,
            "engineered_columns": ENGINEERED_COLUMNS,
        },
    }
    (OUT / "nn_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )

    sample = slice(0, 20000)
    weights = last_weights
    embedded = [weights[f"emb_{i}"][categorical[sample, i]] for i in range(len(CATS))]
    hidden = np.concatenate(embedded + [numeric[sample]], axis=1)
    hidden = (hidden - weights["bn0_mean"]) / np.sqrt(weights["bn0_var"] + weights["bn0_eps"]) * weights["bn0_w"] + weights["bn0_b"]
    hidden = np.maximum(hidden @ weights["fc1_w"].T + weights["fc1_b"], 0)
    hidden = (hidden - weights["bn1_mean"]) / np.sqrt(weights["bn1_var"] + weights["bn1_eps"]) * weights["bn1_w"] + weights["bn1_b"]
    hidden = np.maximum(hidden @ weights["fc2_w"].T + weights["fc2_b"], 0)
    numpy_probability = 1 / (1 + np.exp(-(hidden @ weights["fc3_w"][:1].T + weights["fc3_b"][:1]).ravel()))
    with torch.no_grad():
        torch_probability = torch.sigmoid(
            model(tensor_cat[sample], tensor_num[sample])[:, 0]
        ).numpy()
    error = float(np.max(np.abs(numpy_probability - torch_probability)))
    assert error < 1e-4, error
    print(f"numpy parity max_error={error:.3e} elapsed={time.time()-started:.1f}s")


if __name__ == "__main__":
    main()
