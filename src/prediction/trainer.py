"""Reproducible PyTorch model training, temperature calibration, and OOD fitting."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.common.logging_utils import get_logger
from src.perception.features import FEATURE_DIM
from src.prediction.models import build_model
from src.prediction.uncertainty import FeatureOODDetector, TemperatureScaler

logger = get_logger("mayb.prediction.trainer")


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_and_calibrate_model(
    model_type: str,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    checkpoint_path: str | Path,
    curve_path: str | Path | None = None,
    hidden_dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 3,
    dropout: float = 0.15,
    batch_size: int = 64,
    epochs: int = 30,
    lr: float = 8e-4,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a temporal intention model, calibrate temperature on val, and fit OOD detector on train."""
    set_reproducible_seed(seed)
    device = torch.device("cpu")

    x_train = train_data["X"].astype(np.float32)
    ya_train = train_data["y_action"].astype(np.int64)
    yt_train = train_data["y_target"].astype(np.int64)
    yh_train = train_data["y_horizon"].astype(np.float32)

    x_val = val_data["X"].astype(np.float32)
    ya_val = val_data["y_action"].astype(np.int64)
    yt_val = val_data["y_target"].astype(np.int64)
    yh_val = val_data["y_horizon"].astype(np.float32)

    # Fit feature scaler strictly on train split
    feat_mean = np.mean(x_train, axis=(0, 1)).astype(np.float32)
    feat_std = np.maximum(np.std(x_train, axis=(0, 1)), 1e-3).astype(np.float32)

    x_train_norm = (x_train - feat_mean) / feat_std
    x_val_norm = (x_val - feat_mean) / feat_std

    train_ds = TensorDataset(
        torch.from_numpy(x_train_norm),
        torch.from_numpy(ya_train),
        torch.from_numpy(yt_train),
        torch.from_numpy(yh_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_val_norm),
        torch.from_numpy(ya_val),
        torch.from_numpy(yt_val),
        torch.from_numpy(yh_val),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(
        model_type=model_type,
        input_dim=FEATURE_DIM,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    action_criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    target_criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    horizon_criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_action_acc": [],
        "val_macro_f1": [],
        "val_target_acc": [],
    }
    best_score = -1.0
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_n = 0
        for bx, bya, byt, byh in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = (
                1.0 * action_criterion(out["action_logits"], bya)
                + 0.85 * target_criterion(out["target_logits"], byt)
                + 0.35 * horizon_criterion(out["horizon_sec"], byh)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
            total_n += bx.size(0)
        scheduler.step()
        train_loss = running_loss / max(total_n, 1)

        model.eval()
        val_loss = 0.0
        val_n = 0
        val_a_preds, val_a_true = [], []
        val_t_preds, val_t_true = [], []
        with torch.no_grad():
            for bx, bya, byt, byh in val_loader:
                out = model(bx)
                loss = (
                    1.0 * action_criterion(out["action_logits"], bya)
                    + 0.85 * target_criterion(out["target_logits"], byt)
                    + 0.35 * horizon_criterion(out["horizon_sec"], byh)
                )
                val_loss += float(loss.item()) * bx.size(0)
                val_n += bx.size(0)
                val_a_preds.append(out["action_logits"].argmax(dim=-1).numpy())
                val_a_true.append(bya.numpy())
                val_t_preds.append(out["target_logits"].argmax(dim=-1).numpy())
                val_t_true.append(byt.numpy())

        va_p = np.concatenate(val_a_preds)
        va_t = np.concatenate(val_a_true)
        vt_p = np.concatenate(val_t_preds)
        vt_t = np.concatenate(val_t_true)
        val_acc = float(np.mean(va_p == va_t))
        val_f1 = float(f1_score(va_t, va_p, average="macro", zero_division=0))
        val_t_acc = float(np.mean(vt_p == vt_t))
        val_loss_avg = val_loss / max(val_n, 1)

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss_avg, 5))
        history["val_action_acc"].append(round(val_acc, 4))
        history["val_macro_f1"].append(round(val_f1, 4))
        history["val_target_acc"].append(round(val_t_acc, 4))

        composite = 0.6 * val_f1 + 0.4 * val_t_acc
        if composite > best_score:
            best_score = composite
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Post-hoc temperature scaling on validation set
    with torch.no_grad():
        val_a_logits_l, val_t_logits_l = [], []
        for bx, _, _, _ in val_loader:
            out = model(bx)
            val_a_logits_l.append(out["action_logits"].numpy())
            val_t_logits_l.append(out["target_logits"].numpy())
        val_a_logits = np.concatenate(val_a_logits_l, axis=0)
        val_t_logits = np.concatenate(val_t_logits_l, axis=0)

    temp_action = TemperatureScaler().fit(val_a_logits, ya_val)
    temp_target = TemperatureScaler().fit(val_t_logits, yt_val)

    # Fit OOD detector strictly on training embeddings and inputs
    with torch.no_grad():
        train_embs = []
        for bx, _, _, _ in DataLoader(train_ds, batch_size=128, shuffle=False):
            out = model(bx)
            train_embs.append(out["embedding"].numpy())
        train_emb_arr = np.concatenate(train_embs, axis=0)
    ood_detector = FeatureOODDetector()
    ood_detector.fit(train_emb_arr, standardized_inputs=x_train_norm)

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": model_type,
            "model_config": {
                "input_dim": FEATURE_DIM,
                "hidden_dim": hidden_dim,
                "num_heads": num_heads,
                "num_layers": num_layers,
                "dropout": dropout,
            },
            "model_state_dict": model.state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "temp_action": temp_action,
            "temp_target": temp_target,
            "ood_stats": ood_detector.to_dict(),
            "history": history,
        },
        ckpt_path,
    )

    if curve_path is not None:
        _save_training_curve(history, model_type, Path(curve_path))

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        "Completed model training & calibration",
        extra={
            "extra_fields": {
                "model_type": model_type,
                "epochs_ran": len(history["train_loss"]),
                "best_val_macro_f1": max(history["val_macro_f1"]),
                "best_val_target_acc": max(history["val_target_acc"]),
                "temp_action": round(temp_action, 4),
                "param_count": param_count,
            }
        },
    )
    return {
        "model_type": model_type,
        "checkpoint": str(ckpt_path),
        "param_count": param_count,
        "epochs_ran": len(history["train_loss"]),
        "best_val_action_acc": max(history["val_action_acc"]),
        "best_val_macro_f1": max(history["val_macro_f1"]),
        "best_val_target_acc": max(history["val_target_acc"]),
        "temp_action": round(temp_action, 4),
        "temp_target": round(temp_target, 4),
        "history": history,
    }


def _save_training_curve(history: dict[str, list[float]], model_type: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#38bdf8", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#f59e0b", linewidth=2)
    axes[0].set_title(f"{model_type} — Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history["val_action_acc"], label="Val Action Acc", color="#22c55e", linewidth=2)
    axes[1].plot(epochs, history["val_macro_f1"], label="Val Macro F1", color="#a855f7", linewidth=2)
    axes[1].plot(epochs, history["val_target_acc"], label="Val Target Acc", color="#3b82f6", linewidth=2)
    axes[1].set_title(f"{model_type} — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
