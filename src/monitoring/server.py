"""FastAPI backend streaming real-time MuJoCo physics, ML intention predictions, and safety telemetry."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.collaboration.orchestrator import MayBOrchestrator
from src.common.config import PROJECT_ROOT, load_config
from src.common.logging_utils import get_logger
from src.simulation.scenarios import SCENARIO_CATALOG

logger = get_logger("mayb.monitoring.server")


class StartSimRequest(BaseModel):
    scenario_id: str = "scenario_01_anticipatory_handover"
    actor_id: str = "actor_10"
    seed: int = 42


class EstopRequest(BaseModel):
    engage: bool
    reason: str = "operator_console_estop"


class UpdateConfigRequest(BaseModel):
    model_type: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.25, le=0.98)
    max_uncertainty_threshold: float | None = Field(default=None, ge=0.1, le=0.95)
    stability_ticks: int | None = Field(default=None, ge=1, le=10)
    webcam_enabled: bool | None = None


class MayBRuntimeState:
    def __init__(self) -> None:
        self.config = load_config()
        self.orchestrator = MayBOrchestrator(config=self.config)
        self.clients: set[WebSocket] = set()
        self.latest_frame = self.orchestrator.reset_episode(
            scenario_id="scenario_01_anticipatory_handover",
            actor_id="actor_10",
            seed=42,
            auto_run=False,
        )
        self._loop_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.clients:
            return
        msg = json.dumps(payload)
        stale: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)

    async def run_loop(self) -> None:
        tick_sec = self.orchestrator.dt
        while True:
            try:
                if self.orchestrator.status == "running":
                    async with self._lock:
                        frame = self.orchestrator.step(advance_sim=True)
                        self.latest_frame = frame
                    await self.broadcast({"type": "telemetry", "data": frame.model_dump()})
                await asyncio.sleep(tick_sec)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Simulation loop error", extra={"extra_fields": {"error": str(exc)}})
                await asyncio.sleep(0.25)


def create_app() -> FastAPI:
    runtime = MayBRuntimeState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime._loop_task = asyncio.create_task(runtime.run_loop())
        yield
        if runtime._loop_task is not None:
            runtime._loop_task.cancel()
            try:
                await runtime._loop_task
            except asyncio.CancelledError:
                pass
        runtime.orchestrator.set_webcam_mode(False)

    application = FastAPI(
        title="MayB Robotics Research Console API",
        version="0.1.0",
        description="Real-time MuJoCo physics, temporal intention prediction, collaboration decision, and safety API.",
        lifespan=lifespan,
    )
    application.state.runtime = runtime

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        ckpt_dir = PROJECT_ROOT / "models" / "checkpoints"
        available_models = [p.stem.replace("_best", "") for p in sorted(ckpt_dir.glob("*_best.pt"))]
        return {
            "status": "ok",
            "mode": "simulation_only",
            "ros2_namespace": runtime.config.system.get("ros2_namespace", "/sim/mayb"),
            "active_model": runtime.orchestrator.predictor.model_name,
            "checkpoint_loaded": runtime.orchestrator.predictor.checkpoint_loaded,
            "available_models": available_models,
            "webcam_active": runtime.orchestrator.use_webcam,
            "scenarios": SCENARIO_CATALOG,
            "thresholds": {
                "confidence_threshold": runtime.orchestrator.decision_engine.confidence_threshold,
                "max_uncertainty_threshold": runtime.orchestrator.decision_engine.max_uncertainty_threshold,
                "stability_ticks": runtime.orchestrator.decision_engine.stability_ticks,
            },
        }

    @application.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return {
            "frame": runtime.latest_frame.model_dump(),
            "thresholds": {
                "confidence_threshold": runtime.orchestrator.decision_engine.confidence_threshold,
                "max_uncertainty_threshold": runtime.orchestrator.decision_engine.max_uncertainty_threshold,
                "stability_ticks": runtime.orchestrator.decision_engine.stability_ticks,
            },
            "active_model": runtime.orchestrator.predictor.model_name,
        }

    @application.post("/api/simulation/start")
    async def start_sim(req: StartSimRequest) -> dict[str, Any]:
        if req.scenario_id not in SCENARIO_CATALOG:
            raise HTTPException(status_code=400, detail=f"Unknown scenario: {req.scenario_id}")
        async with runtime._lock:
            frame = runtime.orchestrator.reset_episode(
                scenario_id=req.scenario_id,
                actor_id=req.actor_id,
                seed=req.seed,
                auto_run=True,
            )
            runtime.latest_frame = frame
        await runtime.broadcast({"type": "telemetry", "data": frame.model_dump()})
        return {"status": "running", "frame": frame.model_dump()}

    @application.post("/api/simulation/pause")
    async def pause_sim() -> dict[str, Any]:
        async with runtime._lock:
            if runtime.orchestrator.status == "running":
                runtime.orchestrator.status = "paused"
                frame = runtime.orchestrator.step(advance_sim=False)
                runtime.latest_frame = frame
        await runtime.broadcast({"type": "telemetry", "data": runtime.latest_frame.model_dump()})
        return {"status": runtime.orchestrator.status}

    @application.post("/api/simulation/resume")
    async def resume_sim() -> dict[str, Any]:
        async with runtime._lock:
            if not runtime.orchestrator.safety.estop_active:
                runtime.orchestrator.status = "running"
        return {"status": runtime.orchestrator.status}

    @application.post("/api/simulation/reset")
    async def reset_sim(req: StartSimRequest | None = None) -> dict[str, Any]:
        scen = req.scenario_id if req else runtime.orchestrator.current_scenario_id
        actor = req.actor_id if req else "actor_10"
        seed = req.seed if req else 42
        async with runtime._lock:
            frame = runtime.orchestrator.reset_episode(
                scenario_id=scen,
                actor_id=actor,
                seed=seed,
                auto_run=False,
            )
            runtime.latest_frame = frame
        await runtime.broadcast({"type": "telemetry", "data": frame.model_dump()})
        return {"status": runtime.orchestrator.status, "frame": frame.model_dump()}

    @application.post("/api/simulation/step")
    async def step_sim() -> dict[str, Any]:
        async with runtime._lock:
            frame = runtime.orchestrator.step(advance_sim=True)
            runtime.latest_frame = frame
        await runtime.broadcast({"type": "telemetry", "data": frame.model_dump()})
        return {"frame": frame.model_dump()}

    @application.post("/api/simulation/estop")
    async def toggle_estop(req: EstopRequest) -> dict[str, Any]:
        async with runtime._lock:
            if req.engage:
                runtime.orchestrator.trigger_estop(req.reason)
                ok = True
            else:
                ok = runtime.orchestrator.release_estop()
            frame = runtime.orchestrator.step(advance_sim=False)
            runtime.latest_frame = frame
        await runtime.broadcast({"type": "telemetry", "data": frame.model_dump()})
        return {
            "estop_active": runtime.orchestrator.safety.estop_active,
            "released": ok,
            "frame": frame.model_dump(),
        }

    @application.post("/api/config/update")
    async def update_config(req: UpdateConfigRequest) -> dict[str, Any]:
        async with runtime._lock:
            if req.model_type is not None:
                if not runtime.orchestrator.switch_model(req.model_type):
                    raise HTTPException(
                        status_code=404,
                        detail=f"Trained checkpoint for model '{req.model_type}' not found. Run scripts/train_models.py first.",
                    )
            runtime.orchestrator.decision_engine.update_thresholds(
                confidence_threshold=req.confidence_threshold,
                max_uncertainty_threshold=req.max_uncertainty_threshold,
                stability_ticks=req.stability_ticks,
            )
            if req.webcam_enabled is not None:
                webcam_ok = runtime.orchestrator.set_webcam_mode(req.webcam_enabled)
                if req.webcam_enabled and not webcam_ok:
                    raise HTTPException(
                        status_code=400,
                        detail=runtime.orchestrator.webcam.last_error
                        or "Local webcam could not be opened or MediaPipe unavailable.",
                    )
                frame = runtime.orchestrator.step(advance_sim=False)
                runtime.latest_frame = frame
        await runtime.broadcast({"type": "telemetry", "data": runtime.latest_frame.model_dump()})
        return {
            "active_model": runtime.orchestrator.predictor.model_name,
            "webcam_active": runtime.orchestrator.use_webcam,
            "status": runtime.orchestrator.status,
            "frame": runtime.latest_frame.model_dump(),
            "thresholds": {
                "confidence_threshold": runtime.orchestrator.decision_engine.confidence_threshold,
                "max_uncertainty_threshold": runtime.orchestrator.decision_engine.max_uncertainty_threshold,
                "stability_ticks": runtime.orchestrator.decision_engine.stability_ticks,
            },
        }

    @application.get("/api/webcam/preview")
    async def get_webcam_preview() -> Response:
        if not runtime.orchestrator.use_webcam:
            return Response(status_code=204)
        jpg = runtime.orchestrator.webcam.get_preview_jpeg()
        if not jpg:
            return Response(status_code=204)
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @application.get("/api/research/results")
    async def get_research_results() -> dict[str, Any]:
        exp_dir = PROJECT_ROOT / "experiments"
        data: dict[str, Any] = {}
        for key, fname in [
            ("evaluation", "evaluation_report.json"),
            ("training", "training_summary.json"),
            ("scenarios", "scenario_benchmarks.json"),
        ]:
            fpath = exp_dir / fname
            if fpath.exists():
                with fpath.open("r", encoding="utf-8") as handle:
                    data[key] = json.load(handle)
            else:
                data[key] = None
        return data

    @application.post("/api/research/run_benchmark")
    async def run_scenario_benchmark() -> dict[str, Any]:
        from src.evaluation.benchmark_runner import run_all_scenarios_benchmark

        async with runtime._lock:
            res = run_all_scenarios_benchmark(checkpoint_model=runtime.orchestrator.predictor.model_name)
        return res

    @application.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        runtime.clients.add(ws)
        try:
            await ws.send_text(json.dumps({"type": "telemetry", "data": runtime.latest_frame.model_dump()}))
            while True:
                # Keep socket open & support ping/command messages
                _ = await ws.receive_text()
        except WebSocketDisconnect:
            runtime.clients.discard(ws)
        except Exception:
            runtime.clients.discard(ws)

    dist_dir = PROJECT_ROOT / "dashboard" / "dist"
    if dist_dir.exists():
        application.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="dashboard")

    return application


app = create_app()
