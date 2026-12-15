"""Real-time trained model inference service with uncertainty & OOD reporting."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.common.logging_utils import get_logger
from src.common.schemas import (
    ACTION_LABELS,
    ActionLabel,
    IntentionPrediction,
    OBJECT_TARGETS,
    ObjectTarget,
    TopKPrediction,
)
from src.perception.features import FEATURE_DIM
from src.prediction.baselines import HeuristicKinematicBaseline
from src.prediction.models import build_model
from src.prediction.uncertainty import FeatureOODDetector, normalized_entropy, predict_with_uncertainty

logger = get_logger("mayb.prediction.inference")


class IntentionInferenceService:
    """Loads a trained PyTorch checkpoint and runs calibrated probabilistic anticipation."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        mc_samples: int = 8,
        ambiguity_threshold: float = 0.56,
    ) -> None:
        self.device = torch.device("cpu")
        self.mc_samples = mc_samples
        self.ambiguity_threshold = ambiguity_threshold
        self.model_name = "unloaded"
        self.model: torch.nn.Module | None = None
        self.heuristic = HeuristicKinematicBaseline()
        self.feat_mean = np.zeros(FEATURE_DIM, dtype=np.float32)
        self.feat_std = np.ones(FEATURE_DIM, dtype=np.float32)
        self.temp_action = 1.0
        self.temp_target = 1.0
        self.ood_detector = FeatureOODDetector()
        self.checkpoint_loaded = False

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        path = Path(checkpoint_path)
        payload: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=False)
        model_type = str(payload["model_type"])
        cfg = payload.get("model_config", {})
        model = build_model(
            model_type=model_type,
            input_dim=int(cfg.get("input_dim", FEATURE_DIM)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_heads=int(cfg.get("num_heads", 4)),
            num_layers=int(cfg.get("num_layers", 3)),
            dropout=float(cfg.get("dropout", 0.15)),
        )
        model.load_state_dict(payload["model_state_dict"])
        model.to(self.device)
        model.eval()

        self.model = model
        self.model_name = model_type
        self.feat_mean = np.asarray(payload["feat_mean"], dtype=np.float32)
        self.feat_std = np.maximum(np.asarray(payload["feat_std"], dtype=np.float32), 1e-4)
        self.temp_action = float(payload.get("temp_action", 1.0))
        self.temp_target = float(payload.get("temp_target", 1.0))
        self.ood_detector = FeatureOODDetector.from_dict(payload.get("ood_stats", {}))
        self.checkpoint_loaded = True
        logger.info(
            "Loaded trained intention model checkpoint",
            extra={"extra_fields": {"model": model_type, "path": str(path), "temp": self.temp_action}},
        )

    def predict(self, window: np.ndarray, timestamp: float, top_k: int = 4) -> IntentionPrediction:
        t0 = time.perf_counter()
        if window.ndim == 2:
            batch = window[None, :, :]
        else:
            batch = window

        if self.model is not None and self.checkpoint_loaded:
            normed = ((batch - self.feat_mean) / self.feat_std).astype(np.float32)
            x_t = torch.from_numpy(normed).to(self.device)
            res = predict_with_uncertainty(
                self.model,
                x_t,
                temperature_action=self.temp_action,
                temperature_target=self.temp_target,
                mc_samples=self.mc_samples,
                ood_detector=self.ood_detector,
            )
            a_probs = res["action_probs"][0]
            t_probs = res["target_probs"][0]
            horizon = float(res["horizons"][0])
            uncertainty = float(res["uncertainty"][0])
            epistemic = float(res["epistemic_uncertainty"][0])
            aleatoric = float(res["aleatoric_uncertainty"][0])
            ood_score = float(res["ood_score"][0])
            confidence = float(res["confidence"][0])
            model_name = self.model_name
        else:
            # Explicit fallback only when no trained checkpoint is loaded yet (e.g. unit smoke test)
            a_p, t_p, h_p = self.heuristic.predict_batch(batch)
            a_probs = a_p[0]
            t_probs = t_p[0]
            horizon = float(h_p[0])
            aleatoric = float(normalized_entropy(a_probs))
            epistemic = 0.08
            ood_score = 0.0
            uncertainty = float(np.clip(aleatoric + epistemic, 0.0, 1.0))
            confidence = float(np.max(a_probs))
            model_name = "heuristic_fallback"

        a_probs = a_probs / np.sum(a_probs)
        t_probs = t_probs / np.sum(t_probs)

        best_a_idx = int(np.argmax(a_probs))
        best_t_idx = int(np.argmax(t_probs))
        pred_action = ACTION_LABELS[best_a_idx]
        pred_target = OBJECT_TARGETS[best_t_idx]

        sorted_idx = np.argsort(-a_probs)[:top_k]
        top_k_list = [
            TopKPrediction(action=ACTION_LABELS[int(idx)], probability=round(float(a_probs[idx]), 4))
            for idx in sorted_idx
        ]

        is_ambiguous = bool(
            pred_action == ActionLabel.AMBIGUOUS_OR_UNKNOWN
            or uncertainty >= self.ambiguity_threshold
            or ood_score >= 0.85
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return IntentionPrediction(
            timestamp=round(timestamp, 4),
            model_name=model_name,
            predicted_action=pred_action,
            target_object=pred_target,
            action_probabilities={ACTION_LABELS[i].value: round(float(a_probs[i]), 5) for i in range(len(ACTION_LABELS))},
            target_probabilities={OBJECT_TARGETS[i].value: round(float(t_probs[i]), 5) for i in range(len(OBJECT_TARGETS))},
            top_k_actions=top_k_list,
            prediction_horizon_seconds=round(horizon, 3),
            confidence=round(confidence, 4),
            uncertainty=round(uncertainty, 4),
            epistemic_uncertainty=round(epistemic, 4),
            aleatoric_uncertainty=round(aleatoric, 4),
            ood_score=round(ood_score, 4),
            is_ambiguous=is_ambiguous,
            inference_latency_ms=round(latency_ms, 3),
        )
