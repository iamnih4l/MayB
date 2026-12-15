"""Unit tests for procedural dataset splits, external dataset adapters, and evaluation metrics."""

from __future__ import annotations

import numpy as np

from src.common.schemas import ActionLabel, ObjectTarget
from src.evaluation.metrics import compute_brier_score, compute_ece, evaluate_predictions
from src.prediction.dataset_adapters import load_assembly101_annotations, load_epic_kitchens_annotations
from src.simulation.data_generator import TEST_ACTORS, TRAIN_ACTORS, VAL_ACTORS, generate_split_dataset


def test_actor_splits_are_strictly_disjoint() -> None:
    assert set(TRAIN_ACTORS).isdisjoint(set(VAL_ACTORS))
    assert set(TRAIN_ACTORS).isdisjoint(set(TEST_ACTORS))
    assert set(VAL_ACTORS).isdisjoint(set(TEST_ACTORS))


def test_procedural_generator_produces_valid_windows() -> None:
    data = generate_split_dataset(split="val", num_episodes=4, window_size=30, seed=123)
    assert data["X"].ndim == 3
    assert data["X"].shape[1:] == (30, 70)
    assert np.all(np.isfinite(data["X"]))
    assert len(data["y_action"]) == len(data["X"])
    assert np.all((data["y_horizon"] >= 0.2) & (data["y_horizon"] <= 3.0))


def test_evaluation_metrics_brier_ece_and_confusion_matrix() -> None:
    n = 40
    k_a = len(ActionLabel)
    k_t = len(ObjectTarget)
    y_a = np.arange(n) % k_a
    y_t = np.arange(n) % k_t

    # Nearly perfect probabilities
    p_a = np.full((n, k_a), 0.01 / (k_a - 1))
    p_a[np.arange(n), y_a] = 0.99
    p_t = np.full((n, k_t), 0.01 / (k_t - 1))
    p_t[np.arange(n), y_t] = 0.99

    brier = compute_brier_score(p_a, y_a)
    ece = compute_ece(p_a, y_a)
    assert brier < 0.01
    assert ece < 0.02

    res = evaluate_predictions(
        p_a,
        y_a,
        p_t,
        y_t,
        np.full(n, 1.2),
        np.full(n, 1.2),
        lead_times=np.linspace(0.3, 2.5, n),
    )
    assert res["top1_accuracy"] == 1.0
    assert res["macro_f1"] == 1.0
    assert len(res["confusion_matrix"]) == k_a
    assert len(res["horizon_breakdown"]) >= 3


def test_external_dataset_adapters(tmp_path) -> None:
    a_csv = tmp_path / "assembly101.csv"
    a_csv.write_text("video,start_frame,stop_frame,verb,noun\nv1,10,55,pick up,wheel\n", encoding="utf-8")
    a_recs = load_assembly101_annotations(a_csv)
    assert len(a_recs) == 1
    assert a_recs[0]["aura_mapped_action"] == ActionLabel.PICK_UP_OBJECT.value

    e_csv = tmp_path / "epic.csv"
    e_csv.write_text("narration_id,start_timestamp,stop_timestamp,verb\nn1,00:01,00:03,put\n", encoding="utf-8")
    e_recs = load_epic_kitchens_annotations(e_csv)
    assert len(e_recs) == 1
    assert e_recs[0]["aura_mapped_action"] == ActionLabel.PLACE_OBJECT.value
