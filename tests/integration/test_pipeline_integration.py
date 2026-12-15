"""Integration tests linking perception, prediction, decision, planning, MuJoCo, and FastAPI."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from src.collaboration.orchestrator import AuraOrchestrator
from src.common.config import PROJECT_ROOT, load_config
from src.common.schemas import RobotDecisionType
from src.monitoring.server import create_app


def test_perception_to_decision_to_motion_planner_integration() -> None:
    cfg = load_config()
    ckpt = PROJECT_ROOT / "models" / "checkpoints" / "gru_best.pt"
    orch = AuraOrchestrator(config=cfg, checkpoint_path=ckpt if ckpt.exists() else None)
    orch.reset_episode(scenario_id="scenario_01_anticipatory_handover", actor_id="actor_10", seed=77, auto_run=True)

    initial_qpos = np.array(orch.sim.get_arm_qpos())
    moved = False
    dispatched = False

    for _ in range(180):
        frame = orch.step(advance_sim=True)
        assert frame.prediction is not None
        assert frame.decision is not None
        if frame.decision.decision in {RobotDecisionType.RETRIEVE_COMPONENT, RobotDecisionType.PREPARE_HANDOVER}:
            dispatched = True
        curr_qpos = np.array(frame.scene.robot_qpos)
        if float(np.linalg.norm(curr_qpos - initial_qpos)) > 0.12:
            moved = True
        if dispatched and moved:
            break

    assert dispatched is True
    assert moved is True


def test_fastapi_backend_and_websocket_telemetry_integration() -> None:
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["mode"] == "simulation_only"
        assert "scenario_01_anticipatory_handover" in body["scenarios"]

        # Step simulation via REST and validate payload schema
        s_resp = client.post("/api/simulation/step")
        assert s_resp.status_code == 200
        frame = s_resp.json()["frame"]
        assert "scene" in frame and "human" in frame and "prediction" in frame and "decision" in frame

        # Test WebSocket live packet delivery
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "telemetry"
            assert msg["data"]["scenario_id"] == "scenario_01_anticipatory_handover"

        # Test E-stop engage & release through API
        estop_on = client.post("/api/simulation/estop", json={"engage": True, "reason": "integration_test"})
        assert estop_on.status_code == 200
        assert estop_on.json()["estop_active"] is True

        estop_off = client.post("/api/simulation/estop", json={"engage": False})
        assert estop_off.status_code == 200
        assert estop_off.json()["estop_active"] is False

        # Verify built dashboard static UI and favicon are served at root
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert 'id="root"' in root_resp.text
        assert "/favicon.svg" in root_resp.text

        fav_resp = client.get("/favicon.svg")
        assert fav_resp.status_code == 200
        assert "<svg" in fav_resp.text

        # Verify research analytics results endpoint serves evaluation, training, and scenario reports
        research_resp = client.get("/api/research/results")
        assert research_resp.status_code == 200
        research_body = research_resp.json()
        assert isinstance(research_body.get("evaluation"), dict)
        assert isinstance(research_body.get("training"), dict)
        assert isinstance(research_body.get("scenarios"), dict)

        # Verify simulation start endpoint
        start_resp = client.post("/api/simulation/start", json={"scenario_id": "scenario_01_anticipatory_handover"})
        assert start_resp.status_code == 200
        assert start_resp.json()["status"] == "running"

        # Pause simulation cleanly before config updates
        pause_resp = client.post("/api/simulation/pause")
        assert pause_resp.status_code == 200

        # Verify runtime model & confidence threshold switching and restore defaults
        cfg_tcn = client.post("/api/config/update", json={"model_type": "tcn", "confidence_threshold": 0.70})
        assert cfg_tcn.status_code == 200
        cfg_restore = client.post("/api/config/update", json={"model_type": "st_transformer", "confidence_threshold": 0.68})
        assert cfg_restore.status_code == 200
