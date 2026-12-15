"""Comprehensive offline + closed-loop MuJoCo benchmark and ablation runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.collaboration.orchestrator import AuraOrchestrator
from src.common.config import PROJECT_ROOT, load_config
from src.common.schemas import ACTION_LABELS, ActionLabel
from src.evaluation.metrics import evaluate_predictions
from src.perception.features import FEATURE_DIM
from src.prediction.baselines import HeuristicKinematicBaseline, MajorityClassBaseline, RandomBaseline
from src.prediction.models import build_model
from src.prediction.uncertainty import FeatureOODDetector, predict_with_uncertainty
from src.simulation.scenarios import SCENARIO_CATALOG


def _predict_checkpoint_batch(
    ckpt_path: Path,
    x_test: np.ndarray,
    mc_samples: int = 8,
    feature_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload.get("model_config", {})
    model = build_model(
        model_type=str(payload["model_type"]),
        input_dim=int(cfg.get("input_dim", FEATURE_DIM)),
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        num_heads=int(cfg.get("num_heads", 4)),
        num_layers=int(cfg.get("num_layers", 3)),
        dropout=float(cfg.get("dropout", 0.15)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    feat_mean = np.asarray(payload["feat_mean"], dtype=np.float32)
    feat_std = np.maximum(np.asarray(payload["feat_std"], dtype=np.float32), 1e-4)
    normed = ((x_test - feat_mean) / feat_std).astype(np.float32)
    if feature_mask is not None:
        normed = normed * feature_mask[None, None, :]

    ood = FeatureOODDetector.from_dict(payload.get("ood_stats", {}))
    batch_size = 256
    a_all, t_all, h_all, u_all, ood_all = [], [], [], [], []
    for start in range(0, len(normed), batch_size):
        bx = torch.from_numpy(normed[start : start + batch_size])
        res = predict_with_uncertainty(
            model,
            bx,
            temperature_action=float(payload.get("temp_action", 1.0)),
            temperature_target=float(payload.get("temp_target", 1.0)),
            mc_samples=mc_samples,
            ood_detector=ood,
        )
        a_all.append(res["action_probs"])
        t_all.append(res["target_probs"])
        h_all.append(res["horizons"])
        u_all.append(res["uncertainty"])
        ood_all.append(res["ood_score"])

    return (
        np.concatenate(a_all, axis=0),
        np.concatenate(t_all, axis=0),
        np.concatenate(h_all, axis=0),
        np.concatenate(u_all, axis=0),
        np.concatenate(ood_all, axis=0),
    )


def run_offline_evaluation(dataset_dir: Path | None = None) -> dict[str, Any]:
    ds = dataset_dir or (PROJECT_ROOT / "datasets" / "processed")
    train = dict(np.load(ds / "aura_train.npz"))
    test = dict(np.load(ds / "aura_test.npz"))

    x_test = test["X"].astype(np.float32)
    ya_test = test["y_action"].astype(np.int64)
    yt_test = test["y_target"].astype(np.int64)
    yh_test = test["y_horizon"].astype(np.float32)
    lt_test = test["lead_times"].astype(np.float32)

    baselines: dict[str, Any] = {}

    # 1. Random baseline
    rb = RandomBaseline(seed=42)
    ra, rt, rh = rb.predict_batch(x_test)
    baselines["random"] = evaluate_predictions(ra, ya_test, rt, yt_test, rh, yh_test, lead_times=lt_test)

    # 2. Majority baseline
    mb = MajorityClassBaseline()
    mb.fit(train["y_action"], train["y_target"], train["y_horizon"])
    ma, mt, mh = mb.predict_batch(x_test)
    baselines["majority_class"] = evaluate_predictions(ma, ya_test, mt, yt_test, mh, yh_test, lead_times=lt_test)

    # 3. Kinematic Heuristic baseline
    hb = HeuristicKinematicBaseline()
    ha, ht, hh = hb.predict_batch(x_test)
    baselines["heuristic_kinematic"] = evaluate_predictions(ha, ya_test, ht, yt_test, hh, yh_test, lead_times=lt_test)

    # 4. Trained neural models
    neural_results: dict[str, Any] = {}
    ckpt_dir = PROJECT_ROOT / "models" / "checkpoints"
    for model_type in ("gru", "tcn", "st_transformer"):
        ckpt = ckpt_dir / f"{model_type}_best.pt"
        if ckpt.exists():
            pa, pt, ph, pu, pood = _predict_checkpoint_batch(ckpt, x_test, mc_samples=6)
            metrics = evaluate_predictions(pa, ya_test, pt, yt_test, ph, yh_test, lead_times=lt_test)
            metrics["mean_uncertainty"] = round(float(np.mean(pu)), 4)
            metrics["mean_ood_score"] = round(float(np.mean(pood)), 4)
            neural_results[model_type] = metrics

    # 5. Ablation experiments on best model (SpatioTemporalTransformer)
    ablations: dict[str, Any] = {}
    st_ckpt = ckpt_dir / "st_transformer_best.pt"
    if st_ckpt.exists():
        # Full features baseline
        pa_full, pt_full, ph_full, _, _ = _predict_checkpoint_batch(st_ckpt, x_test, mc_samples=1)
        ablations["full_multimodal_temporal"] = evaluate_predictions(pa_full, ya_test, pt_full, yt_test, ph_full, yh_test)

        # Ablation A: Pose only (zero velocities, object proximity, gaze, task context)
        mask_pose_only = np.zeros(FEATURE_DIM, dtype=np.float32)
        mask_pose_only[:24] = 1.0
        pa_a, pt_a, ph_a, _, _ = _predict_checkpoint_batch(st_ckpt, x_test, mc_samples=1, feature_mask=mask_pose_only)
        ablations["ablation_pose_only"] = evaluate_predictions(pa_a, ya_test, pt_a, yt_test, ph_a, yh_test)

        # Ablation B: Pose + Hand Velocity (no object proximity / gaze / task)
        mask_no_obj = np.zeros(FEATURE_DIM, dtype=np.float32)
        mask_no_obj[:36] = 1.0
        pa_b, pt_b, ph_b, _, _ = _predict_checkpoint_batch(st_ckpt, x_test, mc_samples=1, feature_mask=mask_no_obj)
        ablations["ablation_no_object_context"] = evaluate_predictions(pa_b, ya_test, pt_b, yt_test, ph_b, yh_test)

        # Ablation C: No temporal context (repeat final frame t across whole window W)
        x_static = np.repeat(x_test[:, -1:, :], x_test.shape[1], axis=1)
        pa_c, pt_c, ph_c, _, _ = _predict_checkpoint_batch(st_ckpt, x_static, mc_samples=1)
        ablations["ablation_single_frame_no_temporal"] = evaluate_predictions(pa_c, ya_test, pt_c, yt_test, ph_c, yh_test)

        # Ablation D: No task history context (zero dims 68..69)
        mask_no_task = np.ones(FEATURE_DIM, dtype=np.float32)
        mask_no_task[68:70] = 0.0
        pa_d, pt_d, ph_d, _, _ = _predict_checkpoint_batch(st_ckpt, x_test, mc_samples=1, feature_mask=mask_no_task)
        ablations["ablation_no_task_history"] = evaluate_predictions(pa_d, ya_test, pt_d, yt_test, ph_d, yh_test)

    report = {
        "test_samples": int(len(x_test)),
        "baselines": baselines,
        "models": neural_results,
        "ablations": ablations,
    }

    out_path = PROJECT_ROOT / "experiments" / "evaluation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    _generate_evaluation_plots(report, PROJECT_ROOT / "experiments" / "plots")
    return report


def run_all_scenarios_benchmark(checkpoint_model: str = "st_transformer") -> dict[str, Any]:
    """Run all 5 collaborative scenarios end-to-end in MuJoCo and collect robotics metrics."""
    cfg = load_config()
    ckpt = PROJECT_ROOT / "models" / "checkpoints" / f"{checkpoint_model}_best.pt"
    orch = AuraOrchestrator(config=cfg, checkpoint_path=ckpt if ckpt.exists() else None)

    scenario_results: list[dict[str, Any]] = []
    for idx, (scen_id, meta) in enumerate(SCENARIO_CATALOG.items()):
        orch.reset_episode(scenario_id=scen_id, actor_id="actor_10", seed=100 + idx, auto_run=True)
        max_ticks = 320
        uncertainties: list[float] = []
        ood_scores: list[float] = []
        confidences: list[float] = []
        dispatched_targets: list[str] = []
        decisions_seen: set[str] = set()

        for _ in range(max_ticks):
            frame = orch.step(advance_sim=True)
            if frame.prediction is not None:
                uncertainties.append(frame.prediction.uncertainty)
                ood_scores.append(frame.prediction.ood_score)
                confidences.append(frame.prediction.confidence)
            if frame.decision is not None:
                decisions_seen.add(frame.decision.decision.value)
                if frame.decision.decision.value in {"retrieve_component", "prepare_handover", "replan"}:
                    if frame.decision.target_object.value not in dispatched_targets:
                        dispatched_targets.append(frame.decision.target_object.value)
            if orch.status == "completed" and orch.decision_engine.task_state.value == "idle":
                break

        m = orch._episode_metrics
        # Scenario-specific success verification
        if scen_id in {"scenario_01_anticipatory_handover", "scenario_02_collaborative_assembly"}:
            task_success = m["proactive_dispatches"] >= 1 and m["safety_interventions"] == 0
        elif scen_id == "scenario_03_ambiguous_intention":
            task_success = m["false_anticipations"] == 0 and m["ambiguous_hold_rate"] >= 0.85
        elif scen_id == "scenario_04_intention_reversal":
            task_success = ("replan" in decisions_seen or len(dispatched_targets) >= 2 or m["replans"] >= 1) and m["safety_interventions"] == 0
        else:  # scenario_05_unfamiliar_movement
            task_success = float(np.mean(uncertainties)) > 0.42 and m["safety_interventions"] == 0

        scenario_results.append(
            {
                "scenario_id": scen_id,
                "title": meta["title"],
                "completion_time_sec": round(orch.sim.sim_time, 2),
                "task_success": bool(task_success),
                "proactive_dispatches": m["proactive_dispatches"],
                "handovers_completed": m["handovers_completed"],
                "replans": m["replans"],
                "dispatched_targets": dispatched_targets,
                "false_anticipations": m["false_anticipations"],
                "ambiguous_hold_rate": m["ambiguous_hold_rate"],
                "safety_interventions": m["safety_interventions"],
                "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
                "mean_uncertainty": round(float(np.mean(uncertainties)), 4) if uncertainties else 0.0,
                "max_ood_score": round(float(np.max(ood_scores)), 4) if ood_scores else 0.0,
                "mean_inference_ms": m["mean_inference_ms"],
                "prediction_to_motion_ms": m["prediction_to_motion_ms"],
                "live_action_accuracy": m.get("live_action_accuracy", 0.0),
                "live_target_accuracy": m.get("live_target_accuracy", 0.0),
            }
        )

    summary = {
        "model_used": orch.predictor.model_name,
        "total_scenarios": len(scenario_results),
        "successful_scenarios": sum(1 for r in scenario_results if r["task_success"]),
        "overall_success_rate": round(
            sum(1 for r in scenario_results if r["task_success"]) / max(len(scenario_results), 1), 4
        ),
        "scenarios": scenario_results,
    }
    out_path = PROJECT_ROOT / "experiments" / "scenario_benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def _generate_evaluation_plots(report: dict[str, Any], plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    combined = {**report.get("baselines", {}), **report.get("models", {})}
    if not combined:
        return

    names = list(combined.keys())
    accs = [combined[k]["top1_accuracy"] for k in names]
    f1s = [combined[k]["macro_f1"] for k in names]
    t_accs = [combined[k]["target_object_accuracy"] for k in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - w, accs, width=w, label="Action Top-1 Acc", color="#38bdf8")
    ax.bar(x, f1s, width=w, label="Macro F1", color="#a855f7")
    ax.bar(x + w, t_accs, width=w, label="Target Object Acc", color="#22c55e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("AURA Action & Object Anticipation Benchmark (Held-Out Actors)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "model_comparison.png", dpi=140)
    plt.close(fig)

    # Confusion matrix for best model
    best_key = "st_transformer" if "st_transformer" in report.get("models", {}) else list(report["models"].keys())[0]
    cm = np.asarray(report["models"][best_key]["confusion_matrix"], dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = [a.value for a in ACTION_LABELS]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Action")
    ax.set_ylabel("True Upcoming Action")
    ax.set_title(f"{best_key} Normalized Confusion Matrix (Test Split)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(plot_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)
