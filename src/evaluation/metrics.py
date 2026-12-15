"""Research evaluation metrics, calibration scores, and ablation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.common.schemas import ACTION_LABELS, OBJECT_TARGETS


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over maximum predicted confidence."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / max(n, 1)) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_top_k_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    k_eff = min(k, probs.shape[1])
    top_k = np.argsort(-probs, axis=1)[:, :k_eff]
    hits = [int(y_true[i] in top_k[i]) for i in range(len(y_true))]
    return float(np.mean(hits)) if hits else 0.0


def evaluate_predictions(
    action_probs: np.ndarray,
    y_action: np.ndarray,
    target_probs: np.ndarray,
    y_target: np.ndarray,
    pred_horizons: np.ndarray,
    true_horizons: np.ndarray,
    lead_times: np.ndarray | None = None,
    dt: float = 0.05,
) -> dict[str, Any]:
    """Compute complete classification, anticipation, calibration, and horizon metrics."""
    y_pred = np.argmax(action_probs, axis=1)
    t_pred = np.argmax(target_probs, axis=1)

    top1 = float(accuracy_score(y_action, y_pred))
    top5 = compute_top_k_accuracy(action_probs, y_action, k=5)
    target_acc = float(accuracy_score(y_target, t_pred))

    labels = list(range(len(ACTION_LABELS)))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_action, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_action, y_pred, labels=labels)
    brier = compute_brier_score(action_probs, y_action)
    ece = compute_ece(action_probs, y_action, n_bins=15)

    # Time-to-action regression error
    tta_mae = float(np.mean(np.abs(pred_horizons - true_horizons)))
    tta_rmse = float(np.sqrt(np.mean((pred_horizons - true_horizons) ** 2)))

    # False anticipations per minute (high-confidence proactive triggers during ambiguous or wrong target)
    ambiguous_idx = ACTION_LABELS.index(next(a for a in ACTION_LABELS if a.value == "ambiguous_or_unknown"))
    proactive_set = {
        i
        for i, a in enumerate(ACTION_LABELS)
        if a.value in {"reach_for_object", "request_assistance", "pick_up_object", "hand_over_object", "change_target_object"}
    }
    confs = np.max(action_probs, axis=1)
    false_anticipations = 0
    for idx in range(len(y_action)):
        if y_pred[idx] in proactive_set and confs[idx] >= 0.65:
            if y_action[idx] == ambiguous_idx or y_pred[idx] != y_action[idx]:
                false_anticipations += 1
    total_minutes = max((len(y_action) * dt) / 60.0, 1e-4)
    false_anticipations_per_min = float(false_anticipations / total_minutes)

    horizon_breakdown: dict[str, dict[str, float]] = {}
    if lead_times is not None:
        for lo, hi, tag in [
            (0.0, 0.8, "0.2-0.8s"),
            (0.8, 1.5, "0.8-1.5s"),
            (1.5, 2.2, "1.5-2.2s"),
            (2.2, 3.5, "2.2-3.5s"),
        ]:
            mask = (lead_times >= lo) & (lead_times < hi)
            if int(np.sum(mask)) > 0:
                _, _, f1_bin, _ = precision_recall_fscore_support(
                    y_action[mask], y_pred[mask], labels=labels, average="macro", zero_division=0
                )
                horizon_breakdown[tag] = {
                    "count": int(np.sum(mask)),
                    "top1_accuracy": round(float(accuracy_score(y_action[mask], y_pred[mask])), 4),
                    "macro_f1": round(float(f1_bin), 4),
                    "target_accuracy": round(float(accuracy_score(y_target[mask], t_pred[mask])), 4),
                }

    return {
        "top1_accuracy": round(top1, 4),
        "top5_accuracy": round(top5, 4),
        "target_object_accuracy": round(target_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "tta_mae_sec": round(tta_mae, 4),
        "tta_rmse_sec": round(tta_rmse, 4),
        "false_anticipations_per_min": round(false_anticipations_per_min, 3),
        "mean_prediction_lead_time_sec": round(float(np.mean(true_horizons)), 4),
        "confusion_matrix": cm.tolist(),
        "action_labels": [a.value for a in ACTION_LABELS],
        "target_labels": [t.value for t in OBJECT_TARGETS],
        "horizon_breakdown": horizon_breakdown,
    }
