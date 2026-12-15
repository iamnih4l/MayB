"""Unit tests for MayB validated schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.common.schemas import (
    ActionLabel,
    IntentionPrediction,
    ObjectTarget,
    TopKPrediction,
)


def _uniform_action_probs() -> dict[str, float]:
    n = len(ActionLabel)
    val = 1.0 / n
    return {a.value: val for a in ActionLabel}


def test_intention_prediction_valid_schema() -> None:
    probs = _uniform_action_probs()
    pred = IntentionPrediction(
        timestamp=1.5,
        model_name="st_transformer",
        predicted_action=ActionLabel.REACH_FOR_OBJECT,
        target_object=ObjectTarget.BLUE_COMPONENT,
        action_probabilities=probs,
        target_probabilities={t.value: 1.0 / len(ObjectTarget) for t in ObjectTarget},
        top_k_actions=[TopKPrediction(action=ActionLabel.REACH_FOR_OBJECT, probability=probs["reach_for_object"])],
        prediction_horizon_seconds=1.6,
        confidence=0.82,
        uncertainty=0.18,
        epistemic_uncertainty=0.05,
        aleatoric_uncertainty=0.13,
        ood_score=0.12,
        is_ambiguous=False,
        inference_latency_ms=3.4,
    )
    assert pred.target_object == ObjectTarget.BLUE_COMPONENT


def test_intention_prediction_rejects_unnormalized_probs() -> None:
    bad_probs = {a.value: 0.5 for a in ActionLabel}
    with pytest.raises(ValidationError):
        IntentionPrediction(
            timestamp=1.0,
            model_name="gru",
            predicted_action=ActionLabel.WAIT if hasattr(ActionLabel, "WAIT") else ActionLabel.REACH_FOR_OBJECT,
            target_object=ObjectTarget.NONE,
            action_probabilities=bad_probs,
            target_probabilities={t.value: 1.0 / len(ObjectTarget) for t in ObjectTarget},
            top_k_actions=[],
            prediction_horizon_seconds=1.0,
            confidence=0.5,
            uncertainty=0.5,
            epistemic_uncertainty=0.1,
            aleatoric_uncertainty=0.4,
            ood_score=0.0,
        )
