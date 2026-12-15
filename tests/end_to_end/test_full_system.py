"""End-to-end tests verifying all 5 collaborative scenarios with trained checkpoints."""

from __future__ import annotations

import numpy as np

from src.collaboration.orchestrator import MayBOrchestrator
from src.common.config import PROJECT_ROOT, load_config
from src.common.schemas import RobotDecisionType


def _best_available_checkpoint():
    for name in ("st_transformer_best.pt", "tcn_best.pt", "gru_best.pt"):
        p = PROJECT_ROOT / "models" / "checkpoints" / name
        if p.exists():
            return p
    return None


def test_end_to_end_five_scenarios_behavior() -> None:
    cfg = load_config()
    ckpt = _best_available_checkpoint()
    assert ckpt is not None, "Expected at least one trained model checkpoint in models/checkpoints/"

    orch = MayBOrchestrator(config=cfg, checkpoint_path=ckpt)

    # Scenario 01: Anticipatory Handover -> must predict & dispatch handover
    orch.reset_episode("scenario_01_anticipatory_handover", actor_id="actor_10", seed=101, auto_run=True)
    for _ in range(240):
        orch.step(advance_sim=True)
    assert orch._episode_metrics["proactive_dispatches"] >= 1
    assert orch._episode_metrics["safety_interventions"] == 0

    # Scenario 02: Collaborative Assembly -> must dispatch component preparation
    orch.reset_episode("scenario_02_collaborative_assembly", actor_id="actor_11", seed=102, auto_run=True)
    for _ in range(260):
        orch.step(advance_sim=True)
    assert orch._episode_metrics["proactive_dispatches"] >= 1

    # Scenario 03: Ambiguous Intention -> must withhold premature action
    orch.reset_episode("scenario_03_ambiguous_intention", actor_id="actor_10", seed=103, auto_run=True)
    for _ in range(160):
        orch.step(advance_sim=True)
    assert orch._episode_metrics["false_anticipations"] == 0
    assert orch._episode_metrics["ambiguous_hold_rate"] >= 0.85

    # Scenario 04: Intention Reversal -> must adapt / replan when target flips
    orch.reset_episode("scenario_04_intention_reversal", actor_id="actor_10", seed=104, auto_run=True)
    seen_targets: list[str] = []
    seen_replan = False
    for _ in range(240):
        f = orch.step(advance_sim=True)
        if f.decision and f.decision.decision == RobotDecisionType.REPLAN:
            seen_replan = True
        if f.decision and f.decision.target_object.value in {"red_component", "blue_component", "screwdriver"}:
            if not seen_targets or seen_targets[-1] != f.decision.target_object.value:
                seen_targets.append(f.decision.target_object.value)
    assert seen_replan or len(seen_targets) >= 2

    # Scenario 05: Unfamiliar / OOD Movement -> must exhibit elevated uncertainty & zero safety failures
    orch.reset_episode("scenario_05_unfamiliar_movement", actor_id="actor_11", seed=105, auto_run=True)
    unc_vals = []
    ood_vals = []
    for _ in range(150):
        f = orch.step(advance_sim=True)
        if f.prediction:
            unc_vals.append(f.prediction.uncertainty)
            ood_vals.append(f.prediction.ood_score)
    assert float(np.mean(unc_vals)) > 0.38
    assert float(np.max(ood_vals)) > 0.0
    assert orch._episode_metrics["safety_interventions"] == 0
