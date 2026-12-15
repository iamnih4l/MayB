"""Unit tests for temporal intention models, uncertainty estimation, and baselines."""

from __future__ import annotations

import numpy as np
import torch

from src.common.schemas import ActionLabel, ObjectTarget
from src.perception.features import FEATURE_DIM
from src.prediction.baselines import HeuristicKinematicBaseline
from src.prediction.inference import IntentionInferenceService
from src.prediction.models import build_model
from src.prediction.uncertainty import FeatureOODDetector, TemperatureScaler, predict_with_uncertainty


def test_all_neural_architectures_forward_and_probabilities() -> None:
    x = torch.randn(4, 30, FEATURE_DIM)
    for model_type in ("gru", "tcn", "st_transformer"):
        model = build_model(model_type=model_type, hidden_dim=64, num_heads=4, num_layers=2)
        out = model(x)
        assert out["action_logits"].shape == (4, len(ActionLabel))
        assert out["target_logits"].shape == (4, len(ObjectTarget))
        assert out["horizon_sec"].shape == (4,)
        assert torch.all(out["horizon_sec"] > 0.0)


def test_uncertainty_calibration_and_ood_detection() -> None:
    model = build_model("st_transformer", hidden_dim=64, num_heads=4, num_layers=2)
    x_train = torch.randn(20, 30, FEATURE_DIM)
    with torch.no_grad():
        emb = model(x_train)["embedding"].numpy()
    ood = FeatureOODDetector()
    ood.fit(emb, standardized_inputs=x_train.numpy())

    # Normal sample vs far OOD sample
    res_in = predict_with_uncertainty(model, x_train[:2], mc_samples=4, ood_detector=ood)
    res_ood = predict_with_uncertainty(model, x_train[:2] * 12.0, mc_samples=4, ood_detector=ood)
    assert np.allclose(np.sum(res_in["action_probs"], axis=-1), 1.0, atol=1e-4)
    assert float(np.mean(res_ood["ood_score"])) > float(np.mean(res_in["ood_score"]))
    assert float(np.mean(res_ood["uncertainty"])) > float(np.mean(res_in["uncertainty"]))

    scaler = TemperatureScaler()
    temp = scaler.fit(np.random.randn(30, len(ActionLabel)), np.random.randint(0, len(ActionLabel), size=30))
    assert 0.2 <= temp <= 8.0


def test_heuristic_baseline_and_inference_service_schema() -> None:
    window = np.zeros((30, FEATURE_DIM), dtype=np.float32)
    # Simulate velocity aligned with blue_component (index 2 in INTERACTIVE_OBJECTS -> offset 43 + 10)
    window[-1, 24] = -0.35
    window[-1, 27] = 0.35
    window[-1, 42] = 1.0
    window[-1, 53:58] = [0.28, 0.60, 0.85, 0.96, 0.92]

    hb = HeuristicKinematicBaseline()
    ap, tp, hor = hb.predict_batch(window[None, :, :])
    assert ap.shape == (1, len(ActionLabel))
    assert tp.shape == (1, len(ObjectTarget))
    assert np.argmax(tp[0]) == 2  # blue_component

    svc = IntentionInferenceService()
    pred = svc.predict(window, timestamp=1.2)
    assert pred.target_object == ObjectTarget.BLUE_COMPONENT
    assert 0.99 <= sum(pred.action_probabilities.values()) <= 1.01
