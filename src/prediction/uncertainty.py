"""Probabilistic calibration, MC Dropout uncertainty, and OOD detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def normalized_entropy(probs: np.ndarray, axis: int = -1) -> np.ndarray:
    """Shannon entropy normalized to [0, 1] by log(K)."""
    k = probs.shape[axis]
    p = np.clip(probs, 1e-8, 1.0)
    ent = -np.sum(p * np.log(p), axis=axis)
    return ent / max(math.log(k), 1e-6)


class TemperatureScaler:
    """Post-hoc temperature scaling calibrated on validation logits."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        self.temperature = float(initial_temperature)

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 120) -> float:
        device = torch.device("cpu")
        logits_t = torch.tensor(logits, dtype=torch.float32, device=device)
        labels_t = torch.tensor(labels, dtype=torch.long, device=device)
        log_temp = nn.Parameter(torch.zeros(1, device=device))
        optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(0.25, 8.0)
            loss = criterion(logits_t / temp, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(torch.exp(log_temp).clamp(0.25, 8.0).item())
        return self.temperature

    def apply(self, logits: np.ndarray) -> np.ndarray:
        scaled = logits / max(self.temperature, 1e-3)
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_v = np.exp(shifted)
        return exp_v / np.sum(exp_v, axis=-1, keepdims=True)


@dataclass
class FeatureOODDetector:
    """Diagonal + shrinkage Mahalanobis OOD detector on penultimate embeddings and input norms."""

    emb_mean: np.ndarray | None = None
    emb_inv_var: np.ndarray | None = None
    dist_threshold_p95: float = 1.0
    input_z_threshold: float = 3.2

    def fit(self, embeddings: np.ndarray, standardized_inputs: np.ndarray | None = None) -> None:
        self.emb_mean = np.mean(embeddings, axis=0)
        var = np.var(embeddings, axis=0) + 1e-2
        self.emb_inv_var = 1.0 / var
        dists = self._raw_distance(embeddings)
        self.dist_threshold_p95 = float(np.percentile(dists, 95))
        if standardized_inputs is not None:
            max_z = np.mean(np.abs(standardized_inputs), axis=(1, 2))
            self.input_z_threshold = float(max(2.5, np.percentile(max_z, 98)))

    def _raw_distance(self, embeddings: np.ndarray) -> np.ndarray:
        assert self.emb_mean is not None and self.emb_inv_var is not None
        diff = embeddings - self.emb_mean
        return np.sqrt(np.mean((diff**2) * self.emb_inv_var, axis=-1))

    def score(self, embeddings: np.ndarray, standardized_inputs: np.ndarray | None = None) -> np.ndarray:
        if self.emb_mean is None or self.emb_inv_var is None:
            return np.zeros(embeddings.shape[0], dtype=np.float64)
        raw_d = self._raw_distance(embeddings)
        ratio = raw_d / max(self.dist_threshold_p95, 1e-4)
        if standardized_inputs is not None:
            # Capture localized kinematic spikes / missing joints using p95 across features & time
            feat_p95 = np.percentile(np.abs(standardized_inputs), 95, axis=(1, 2))
            in_z = feat_p95 / max(self.input_z_threshold * 1.15, 1e-4)
            ratio = np.maximum(ratio, in_z)
        return np.maximum(0.0, ratio - 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "emb_mean": self.emb_mean.tolist() if self.emb_mean is not None else None,
            "emb_inv_var": self.emb_inv_var.tolist() if self.emb_inv_var is not None else None,
            "dist_threshold_p95": self.dist_threshold_p95,
            "input_z_threshold": self.input_z_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureOODDetector:
        if not data or data.get("emb_mean") is None:
            return cls()
        return cls(
            emb_mean=np.asarray(data["emb_mean"], dtype=np.float64),
            emb_inv_var=np.asarray(data["emb_inv_var"], dtype=np.float64),
            dist_threshold_p95=float(data.get("dist_threshold_p95", 1.0)),
            input_z_threshold=float(data.get("input_z_threshold", 3.2)),
        )


def enable_dropout_only(model: nn.Module) -> None:
    """Enable stochastic Dropout layers during inference while preserving Norm eval behavior."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()


@torch.no_grad()
def predict_with_uncertainty(
    model: nn.Module,
    x_tensor: torch.Tensor,
    temperature_action: float = 1.0,
    temperature_target: float = 1.0,
    mc_samples: int = 8,
    ood_detector: FeatureOODDetector | None = None,
) -> dict[str, np.ndarray]:
    """Run MC Dropout forward passes and return calibrated distributions + uncertainty decomposition."""
    n = x_tensor.shape[0]
    if mc_samples <= 1:
        model.eval()
        out = model(x_tensor)
        a_logits = out["action_logits"].cpu().numpy() / max(temperature_action, 1e-3)
        t_logits = out["target_logits"].cpu().numpy() / max(temperature_target, 1e-3)
        a_probs = _softmax_np(a_logits)
        t_probs = _softmax_np(t_logits)
        aleatoric = normalized_entropy(a_probs)
        epistemic = np.zeros(n, dtype=np.float64)
        horizons = out["horizon_sec"].cpu().numpy()
        embs = out["embedding"].cpu().numpy()
    else:
        enable_dropout_only(model)
        a_stack = []
        t_stack = []
        h_stack = []
        e_stack = []
        for _ in range(mc_samples):
            out = model(x_tensor)
            a_logits = out["action_logits"].cpu().numpy() / max(temperature_action, 1e-3)
            t_logits = out["target_logits"].cpu().numpy() / max(temperature_target, 1e-3)
            a_stack.append(_softmax_np(a_logits))
            t_stack.append(_softmax_np(t_logits))
            h_stack.append(out["horizon_sec"].cpu().numpy())
            e_stack.append(out["embedding"].cpu().numpy())
        model.eval()
        a_mc = np.stack(a_stack, axis=0)  # (T, B, K)
        t_mc = np.stack(t_stack, axis=0)
        a_probs = np.mean(a_mc, axis=0)
        t_probs = np.mean(t_mc, axis=0)
        horizons = np.mean(np.stack(h_stack, axis=0), axis=0)
        embs = np.mean(np.stack(e_stack, axis=0), axis=0)

        total_ent = normalized_entropy(a_probs, axis=-1)
        aleatoric = np.mean(normalized_entropy(a_mc, axis=-1), axis=0)
        epistemic = np.maximum(0.0, total_ent - aleatoric)

    ood_scores = ood_detector.score(embs, x_tensor.cpu().numpy()) if ood_detector else np.zeros(n, dtype=np.float64)
    pred_entropy = normalized_entropy(a_probs, axis=-1)
    # Fuse predictive entropy, epistemic MI, and OOD penalty smoothly into [0, 1]
    ood_penalty = 1.0 - np.exp(-0.85 * np.maximum(0.0, ood_scores))
    total_uncertainty = np.clip(0.75 * pred_entropy + 0.35 * epistemic + 0.45 * ood_penalty, 0.0, 1.0)
    confidence = np.clip(np.max(a_probs, axis=-1) * (1.0 - 0.55 * ood_penalty), 0.0, 1.0)

    return {
        "action_probs": a_probs,
        "target_probs": t_probs,
        "horizons": horizons,
        "uncertainty": total_uncertainty,
        "epistemic_uncertainty": np.clip(epistemic, 0.0, 1.0),
        "aleatoric_uncertainty": np.clip(aleatoric, 0.0, 1.0),
        "ood_score": ood_scores,
        "confidence": confidence,
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=-1, keepdims=True)
