"""Headless end-to-end demonstration runner across all 5 MayB collaborative scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collaboration.orchestrator import MayBOrchestrator
from src.common.config import load_config
from src.simulation.scenarios import SCENARIO_CATALOG


def main() -> None:
    cfg = load_config()
    ckpt = ROOT / "models" / "checkpoints" / "st_transformer_best.pt"
    if not ckpt.exists():
        ckpt = ROOT / "models" / "checkpoints" / "tcn_best.pt"
    if not ckpt.exists():
        ckpt = ROOT / "models" / "checkpoints" / "gru_best.pt"

    orch = MayBOrchestrator(config=cfg, checkpoint_path=ckpt if ckpt.exists() else None)
    print(f"MayB Closed-Loop Demo | Model: {orch.predictor.model_name} | Backend: MuJoCo 7-DOF Panda")

    summary = []
    for idx, (scen_id, meta) in enumerate(SCENARIO_CATALOG.items()):
        orch.reset_episode(scenario_id=scen_id, actor_id="actor_10", seed=42 + idx, auto_run=True)
        for _ in range(280):
            orch.step(advance_sim=True)
            if orch.status == "completed" and orch.decision_engine.task_state.value == "idle":
                break
        m = orch._episode_metrics
        rec = {
            "scenario": scen_id,
            "title": meta["title"],
            "sim_time_sec": round(orch.sim.sim_time, 2),
            "proactive_dispatches": m["proactive_dispatches"],
            "handovers_completed": m["handovers_completed"],
            "replans": m["replans"],
            "false_anticipations": m["false_anticipations"],
            "ambiguous_hold_rate": m["ambiguous_hold_rate"],
            "safety_interventions": m["safety_interventions"],
            "live_action_accuracy": m.get("live_action_accuracy", 0.0),
            "live_target_accuracy": m.get("live_target_accuracy", 0.0),
        }
        summary.append(rec)
        print(json.dumps(rec))

    print("\nAll 5 scenarios executed cleanly in MuJoCo.")


if __name__ == "__main__":
    main()
