"""End-to-end closed-loop orchestrator connecting perception, prediction, decision, planning, safety, and MuJoCo."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.common.config import MayBConfig, PROJECT_ROOT, load_config
from src.common.logging_utils import get_logger
from src.common.schemas import (
    ActionLabel,
    CollaborationDecision,
    GroundTruthRecord,
    HumanState,
    IntentionPrediction,
    ObjectTarget,
    RobotDecisionType,
    RobotTaskState,
    SafetyValidationResult,
    SceneState,
    TelemetryFrame,
)
from src.decision.collaboration_manager import CollaborationDecisionEngine
from src.perception.features import TemporalWindowBuffer
from src.perception.tracker import PerceptionEngine
from src.perception.webcam_tracker import WebcamPerceptionSource
from src.prediction.inference import IntentionInferenceService
from src.safety.supervisor import SafetySupervisor
from src.simulation.human_avatar import DEFAULT_ACTORS
from src.simulation.kinematics import PANDA_HOME_QPOS
from src.simulation.mujoco_env import MayBMujocoSimulator
from src.simulation.scenarios import HumanScenarioEngine

logger = get_logger("mayb.collaboration.orchestrator")


class MayBOrchestrator:
    """Drives closed-loop anticipatory HRI in MuJoCo (simulation-only)."""

    def __init__(
        self,
        config: MayBConfig | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.config = config or load_config()
        self.dt = 1.0 / float(self.config.system.get("control_rate_hz", 20.0))

        self.sim = MayBMujocoSimulator(config=self.config)
        self.scenario_engine = HumanScenarioEngine(seed=int(self.config.system.get("seed", 42)))
        self.perception = PerceptionEngine()
        self.webcam = WebcamPerceptionSource()
        self.use_webcam = False

        win_size = int(self.config.perception.get("window_size", 30))
        self.window_buffer = TemporalWindowBuffer(window_size=win_size)

        ckpt = Path(checkpoint_path) if checkpoint_path else PROJECT_ROOT / "models" / "checkpoints" / "st_transformer_best.pt"
        self.predictor = IntentionInferenceService(
            checkpoint_path=ckpt if ckpt.exists() else None,
            mc_samples=int(self.config.prediction.get("mc_dropout_samples", 8)),
        )
        self.safety = SafetySupervisor(config=self.config)
        self.decision_engine = CollaborationDecisionEngine(config=self.config)

        self.status: Literal["idle", "running", "paused", "completed", "estop"] = "idle"
        self.current_scenario_id = "scenario_01_anticipatory_handover"
        self._traj_queue: deque[np.ndarray] = deque()
        self._planner_status = "idle"
        self._gripper_open = True
        self._handover_wait_ticks = 0
        self._grasp_retries = 0
        self._prev_q_cmd_vel = np.zeros(7, dtype=np.float64)
        self.history: list[TelemetryFrame] = []
        self._episode_metrics: dict[str, Any] = self._fresh_metrics()

    def _fresh_metrics(self) -> dict[str, Any]:
        return {
            "frames": 0,
            "correct_action_frames": 0,
            "correct_target_frames": 0,
            "proactive_dispatches": 0,
            "replans": 0,
            "false_anticipations": 0,
            "safety_interventions": 0,
            "handovers_completed": 0,
            "mean_inference_ms": 0.0,
            "prediction_to_motion_ms": 0.0,
            "ambiguous_hold_rate": 0.0,
            "ambiguous_frames": 0,
            "ambiguous_held_frames": 0,
        }

    def switch_model(self, model_type: str) -> bool:
        ckpt = PROJECT_ROOT / "models" / "checkpoints" / f"{model_type}_best.pt"
        if not ckpt.exists():
            return False
        self.predictor.load_checkpoint(ckpt)
        return True

    def set_webcam_mode(self, enabled: bool) -> bool:
        if enabled:
            ok = self.webcam.start()
            if not ok:
                self.use_webcam = False
                return False
            self.use_webcam = True
            self.perception.reset()
            self.window_buffer.reset()
            self.decision_engine.reset()
            self._traj_queue.clear()
            self._planner_status = "idle"
            self._prev_q_cmd_vel = np.zeros(7, dtype=np.float64)
            self.sim.set_human_holding(None)
            if not self.safety.estop_active:
                self.status = "running"
            return True
        self.webcam.stop()
        self.use_webcam = False
        self.perception.reset()
        self.window_buffer.reset()
        return True

    def reset_episode(
        self,
        scenario_id: str = "scenario_01_anticipatory_handover",
        actor_id: str = "actor_10",
        seed: int = 42,
        auto_run: bool = False,
    ) -> TelemetryFrame:
        import torch
        torch.manual_seed(seed)
        self.current_scenario_id = scenario_id
        scene0 = self.sim.reset(object_jitter_seed=seed)
        obj_pos_map = {k: np.asarray(v.position, dtype=np.float64) for k, v in scene0.objects.items()}
        obj_pos_map["handover_zone"] = np.asarray(
            self.config.simulation.get("handover_zone", [0.58, 0.0, 0.56]),
            dtype=np.float64,
        )

        actor = DEFAULT_ACTORS.get(actor_id, DEFAULT_ACTORS["actor_10"])
        self.scenario_engine.reset(
            scenario_id=scenario_id,
            actor=actor,
            object_positions=obj_pos_map,
            seed=seed,
        )
        self.perception.reset()
        self.window_buffer.reset()
        self.webcam.reset_lock()
        self.safety.reset_counters()
        self.decision_engine.reset()
        self._traj_queue.clear()
        self._planner_status = "idle"
        self._gripper_open = True
        self._handover_wait_ticks = 0
        self._grasp_retries = 0
        self._prev_q_cmd_vel = np.zeros(7, dtype=np.float64)
        self.history.clear()
        self._episode_metrics = self._fresh_metrics()
        self.status = "running" if (auto_run or self.use_webcam) else "idle"

        # Produce initial frame cleanly
        return self.step(advance_sim=True)

    def _enqueue_trajectory(self, waypoints: np.ndarray) -> None:
        self._traj_queue.clear()
        for wp in waypoints:
            self._traj_queue.append(np.asarray(wp, dtype=np.float64))

    def _handle_state_transitions(
        self,
        decision: CollaborationDecision,
        scene: SceneState,
        human: HumanState,
    ) -> None:
        state = self.decision_engine.task_state
        target = self.decision_engine.active_target

        if decision.decision == RobotDecisionType.ABORT:
            self._traj_queue.clear()
            self._planner_status = "aborted"
            if state == RobotTaskState.RETRACTING:
                traj = self.sim.plan_to_qpos(PANDA_HOME_QPOS, dt=self.dt)
                if traj.success:
                    self._enqueue_trajectory(traj.waypoints)
                self._gripper_open = True
            return

        if decision.decision == RobotDecisionType.REPLAN and target != ObjectTarget.NONE:
            self._traj_queue.clear()
            self.sim.release_robot_object()
            self._episode_metrics["replans"] += 1
            obj = scene.objects.get(target.value)
            if obj is not None:
                pre_pos = np.asarray(obj.position, dtype=np.float64) + np.array([0.0, 0.0, 0.13])
                traj = self.sim.plan_to_pose(pre_pos, dt=self.dt)
                if traj.success:
                    self._enqueue_trajectory(traj.waypoints)
                    qvel_now = self.sim.get_arm_qvel()
                    self._prev_q_cmd_vel = qvel_now.copy()
                    self.safety._prev_cmd_qvel = qvel_now.copy()
                    self._planner_status = f"replanned:{traj.planner_name}"
                    self.decision_engine.task_state = RobotTaskState.MOVING_TO_PREGRASP
                    self._gripper_open = True
                    return
            self.decision_engine.task_state = RobotTaskState.RETRACTING
            return

        if state == RobotTaskState.PLANNING and target != ObjectTarget.NONE:
            t0 = time.perf_counter()
            obj = scene.objects.get(target.value)
            if obj is None:
                self.decision_engine.task_state = RobotTaskState.IDLE
                return
            pre_pos = np.asarray(obj.position, dtype=np.float64) + np.array([0.0, 0.0, 0.13])
            traj = self.sim.plan_to_pose(pre_pos, dt=self.dt)
            plan_ms = (time.perf_counter() - t0) * 1000.0
            self._episode_metrics["prediction_to_motion_ms"] = round(plan_ms, 2)
            self._episode_metrics["proactive_dispatches"] += 1
            if traj.success:
                self._enqueue_trajectory(traj.waypoints)
                self._planner_status = f"planned:{traj.planner_name}({len(traj.waypoints)}pts)"
                self.decision_engine.task_state = RobotTaskState.MOVING_TO_PREGRASP
                self._gripper_open = True
            else:
                self._planner_status = "plan_failed"
                self.decision_engine.task_state = RobotTaskState.OBSERVING
            return

        # Advance multi-step manipulation phases when current trajectory queue empties
        if len(self._traj_queue) == 0:
            if state == RobotTaskState.MOVING_TO_PREGRASP and target != ObjectTarget.NONE:
                obj = scene.objects.get(target.value)
                if obj is not None:
                    grasp_pos = np.asarray(obj.position, dtype=np.float64) + np.array([0.0, 0.0, 0.036])
                    traj = self.sim.plan_to_pose(grasp_pos, dt=self.dt)
                    if traj.success:
                        self._enqueue_trajectory(traj.waypoints)
                        self._planner_status = "descending_to_grasp"
                        self.decision_engine.task_state = RobotTaskState.GRASPING
                        return
                self.decision_engine.task_state = RobotTaskState.RETRACTING

            elif state == RobotTaskState.GRASPING and target != ObjectTarget.NONE:
                grasped = self.sim.try_grasp_object(target.value)
                self.safety._prev_cmd_qvel = np.zeros(7, dtype=np.float64)
                self._prev_q_cmd_vel = np.zeros(7, dtype=np.float64)
                if grasped:
                    self._gripper_open = False
                    handover = np.asarray(
                        self.config.simulation.get("handover_zone", [0.58, 0.0, 0.56]),
                        dtype=np.float64,
                    )
                    traj = self.sim.plan_to_pose(handover, dt=self.dt)
                    if traj.success:
                        self._enqueue_trajectory(traj.waypoints)
                        self._planner_status = "transporting_to_handover"
                        self.decision_engine.task_state = RobotTaskState.TRANSPORTING
                        return
                self._grasp_retries += 1
                self.decision_engine.task_state = RobotTaskState.RETRACTING

            elif state == RobotTaskState.TRANSPORTING:
                self._handover_wait_ticks = 0
                self._planner_status = "holding_in_handover_zone"
                self.decision_engine.task_state = RobotTaskState.HOLDING_HANDOVER

            elif state == RobotTaskState.HOLDING_HANDOVER:
                self._handover_wait_ticks += 1
                handover = np.asarray(
                    self.config.simulation.get("handover_zone", [0.58, 0.0, 0.56]),
                    dtype=np.float64,
                )
                rw = np.asarray(human.hand_position["right"], dtype=np.float64)
                lw = np.asarray(human.hand_position["left"], dtype=np.float64)
                human_near_handover = min(float(np.linalg.norm(rw - handover)), float(np.linalg.norm(lw - handover))) < 0.30

                if human_near_handover or self._handover_wait_ticks >= 25:
                    self.sim.release_robot_object()
                    self._gripper_open = True
                    self._episode_metrics["handovers_completed"] += 1
                    if self.use_webcam:
                        self.webcam.reset_lock()
                    traj = self.sim.plan_to_qpos(PANDA_HOME_QPOS, dt=self.dt)
                    if traj.success:
                        self._enqueue_trajectory(traj.waypoints)
                    self._planner_status = "retracting_home"
                    self.decision_engine.task_state = RobotTaskState.RETRACTING

            elif state == RobotTaskState.RETRACTING:
                self.decision_engine.active_target = ObjectTarget.NONE
                self.decision_engine.task_state = RobotTaskState.IDLE
                self._planner_status = "idle"

    def step(self, advance_sim: bool = True) -> TelemetryFrame:
        if self.safety.estop_active:
            self.status = "estop"

        scene_before = self.sim.get_scene_state()

        # 1. Obtain human observation (live webcam if enabled, else scenario engine)
        if self.use_webcam:
            avail_targets = {
                k
                for k, v in scene_before.objects.items()
                if k in {"screwdriver", "red_component", "blue_component"}
                and not v.is_held_by_human
                and not v.on_platform
                and not (v.in_handover_zone and not v.is_held_by_robot)
            }
            prev_locked = self.webcam.locked_target
            raw_obs = self.webcam.read_observation(self.sim.sim_time, available_targets=avail_targets)
            new_locked = self.webcam.locked_target
            if new_locked is not None and new_locked != prev_locked:
                # Start a clean causal kinematic window when a human commits to a new target gesture
                self.perception.reset()
                self.window_buffer.reset()
            if raw_obs is None:
                raw_obs = self.webcam._fallback_observation(self.sim.sim_time)
            source = "webcam"
            self.sim.set_human_holding(None)
            gt = None
        else:
            raw_obs = self.scenario_engine.step(dt=self.dt)
            source = "simulation"
            gt = self.scenario_engine.get_ground_truth()

        # Update MuJoCo human avatar mocap bodies & physical object coupling for human segments
        self.sim.update_human_mocap(raw_obs.get("keypoints", {}))
        if gt is not None and self.scenario_engine.definition is not None and not self.use_webcam:
            seg = self.scenario_engine.definition.segments[
                min(self.scenario_engine._segment_idx, len(self.scenario_engine.definition.segments) - 1)
            ]
            if seg.hand_holding:
                self.sim.set_human_holding(seg.hand_holding, raw_obs["hand_position"]["right"])
            elif seg.place_target_on_platform:
                self.sim.place_object_on_platform(seg.place_target_on_platform)
            else:
                self.sim.set_human_holding(None)

        # 2. Perception & strictly causal window extraction
        human_state = self.perception.process_observation(raw_obs, scene_before, dt=self.dt, source=source)
        obs_window = self.window_buffer.push(human_state, scene_before, dt=self.dt)

        # 3. Probabilistic Intention Prediction (receives ONLY causal window)
        prediction = self.predictor.predict(obs_window, timestamp=scene_before.timestamp)

        # 4. Propose velocity-and-acceleration-smoothed target & validate independently with SafetySupervisor
        q_curr = np.asarray(scene_before.robot_qpos, dtype=np.float64)
        if self.safety.estop_active:
            q_raw_target = q_curr.copy()
        elif self._traj_queue:
            q_raw_target = self._traj_queue[0]
        elif self.decision_engine.task_state == RobotTaskState.RECOVERING:
            q_raw_target = self.safety.compute_recovery_step(q_curr, dt=self.dt)
        else:
            q_raw_target = q_curr.copy()

        # Ramp target smoothly inside actuator acceleration & velocity limits before safety check
        if self.safety.estop_active:
            q_desired = q_curr.copy()
        else:
            raw_vel = (q_raw_target - q_curr) / max(self.dt, 1e-4)
            max_dv = self.safety.max_jacc * self.dt * 1.1
            ramped_vel = np.clip(raw_vel, self._prev_q_cmd_vel - max_dv, self._prev_q_cmd_vel + max_dv)
            ramped_vel = np.clip(ramped_vel, -self.safety.max_jvel * 0.78, self.safety.max_jvel * 0.78)
            q_desired = q_curr + ramped_vel * self.dt

        mocap = self.sim.data.mocap_pos.copy() if self.sim.model.nmocap > 0 else None
        ee_des, _, _ = self.sim.kin.forward_kinematics(q_desired)
        in_stationary_handover = (
            self.decision_engine.task_state == RobotTaskState.HOLDING_HANDOVER
            and float(np.linalg.norm(scene_before.robot_qvel)) < 0.08
        )
        safety_res = self.safety.validate_command(
            scene=scene_before,
            human=human_state,
            target_qpos=q_desired,
            dt=self.dt,
            ee_target_pos=ee_des,
            collision_fn=lambda q: not self.sim.kin.is_state_collision_free(
                q, mocap_pos=mocap, min_ee_clearance=0.008
            ),
            stationary_handover=in_stationary_handover,
        )

        # 5. Uncertainty-Aware Collaboration Decision Engine
        warmup_ready = self.window_buffer.observed_frames >= 8
        decision = self.decision_engine.evaluate(
            prediction=prediction,
            scene=scene_before,
            human=human_state,
            safety_status=safety_res,
            planner_status=self._planner_status,
            warmup_ready=warmup_ready,
            allow_new_dispatch=True if self.use_webcam else (not self.scenario_engine.is_completed),
        )

        if advance_sim:
            self._handle_state_transitions(decision, scene_before, human_state)
            if self._traj_queue and safety_res.is_safe and not safety_res.estop_active:
                q_wp = self._traj_queue[0]
                raw_vel = (q_wp - q_curr) / max(self.dt, 1e-4)
                max_dv = self.safety.max_jacc * self.dt * 1.1
                ramped_vel = np.clip(raw_vel, self._prev_q_cmd_vel - max_dv, self._prev_q_cmd_vel + max_dv)
                ramped_vel = np.clip(ramped_vel, -self.safety.max_jvel * 0.78, self.safety.max_jvel * 0.78)
                q_step_target = q_curr + ramped_vel * self.dt
                q_cmd = self.safety.safe_filtered_step(q_curr, q_step_target, safety_res, dt=self.dt)
                self._prev_q_cmd_vel = (q_cmd - q_curr) / max(self.dt, 1e-4)
                if float(np.max(np.abs(q_wp - q_cmd))) < 0.055 or safety_res.speed_scale >= 0.95:
                    self._traj_queue.popleft()
            elif self.decision_engine.task_state == RobotTaskState.RECOVERING and safety_res.is_safe and not safety_res.estop_active:
                q_rec = self.safety.compute_recovery_step(q_curr, dt=self.dt)
                raw_vel = (q_rec - q_curr) / max(self.dt, 1e-4)
                max_dv = self.safety.max_jacc * self.dt * 0.95
                ramped_vel = np.clip(raw_vel, self._prev_q_cmd_vel - max_dv, self._prev_q_cmd_vel + max_dv)
                q_cmd = q_curr + ramped_vel * self.dt
                self._prev_q_cmd_vel = (q_cmd - q_curr) / max(self.dt, 1e-4)
                if float(np.linalg.norm(q_cmd - PANDA_HOME_QPOS)) < 0.08:
                    self.decision_engine.task_state = RobotTaskState.IDLE
            elif not safety_res.is_safe and not safety_res.estop_active:
                q_cmd = q_curr.copy()
                self._prev_q_cmd_vel = np.zeros(7, dtype=np.float64)
            else:
                q_cmd = q_curr.copy()
                self._prev_q_cmd_vel = np.zeros(7, dtype=np.float64)

            self.sim.set_robot_command(q_cmd, gripper_open=self._gripper_open)
            scene_after = self.sim.step_physics()
        else:
            scene_after = scene_before

        # 6. Record strict post-hoc metrics against Ground Truth (never leaked upstream)
        self._update_metrics(prediction, decision, safety_res, gt)
        if not self.use_webcam and self.scenario_engine.is_completed and len(self._traj_queue) == 0 and self.status == "running":
            if self.decision_engine.task_state in {RobotTaskState.IDLE, RobotTaskState.OBSERVING, RobotTaskState.RECOVERING}:
                self.status = "completed"

        frame = TelemetryFrame(
            timestamp=scene_after.timestamp,
            scenario_id=self.current_scenario_id,
            status=self.status,
            sim_time_sec=round(self.sim.sim_time, 3),
            scene=scene_after,
            human=human_state,
            prediction=prediction,
            decision=decision,
            ground_truth=gt,
            metrics_snapshot=dict(self._episode_metrics),
        )
        self.history.append(frame)
        if len(self.history) > 800:
            self.history.pop(0)
        return frame

    def _update_metrics(
        self,
        pred: IntentionPrediction,
        dec: CollaborationDecision,
        safety: SafetyValidationResult,
        gt: GroundTruthRecord | None,
    ) -> None:
        m = self._episode_metrics
        m["frames"] += 1
        n = m["frames"]
        m["mean_inference_ms"] = round(((m["mean_inference_ms"] * (n - 1)) + pred.inference_latency_ms) / n, 3)
        m["safety_interventions"] = self.safety.intervention_count

        if gt is not None:
            if pred.predicted_action == gt.upcoming_action:
                m["correct_action_frames"] += 1
            if pred.target_object == gt.upcoming_target:
                m["correct_target_frames"] += 1
            if gt.is_ambiguous_phase:
                m["ambiguous_frames"] += 1
                if dec.decision in {RobotDecisionType.WAIT, RobotDecisionType.OBSERVE}:
                    m["ambiguous_held_frames"] += 1
                elif dec.decision in {RobotDecisionType.RETRIEVE_COMPONENT, RobotDecisionType.PREPARE_HANDOVER}:
                    m["false_anticipations"] += 1
            m["ambiguous_hold_rate"] = round(
                m["ambiguous_held_frames"] / max(m["ambiguous_frames"], 1), 4
            ) if m["ambiguous_frames"] > 0 else 1.0
            m["live_action_accuracy"] = round(m["correct_action_frames"] / n, 4)
            m["live_target_accuracy"] = round(m["correct_target_frames"] / n, 4)

    def trigger_estop(self, reason: str = "operator_ui_estop") -> None:
        self.safety.trigger_estop(reason)
        self.webcam.reset_lock()
        self._traj_queue.clear()
        self.status = "estop"

    def release_estop(self) -> bool:
        scene = self.sim.get_scene_state()
        last_human = self.history[-1].human if self.history else HumanState(
            timestamp=scene.timestamp,
            frame_index=scene.step_index,
            keypoints={"pelvis": [1.06, 0.0, 0.62]},
            hand_position={"right": [0.90, 0.22, 0.68], "left": [0.90, -0.22, 0.68]},
            body_orientation={"yaw_rad": 3.14, "pitch_rad": 0.0, "gaze_x": -1.0, "gaze_y": 0.0, "gaze_z": 0.0},
            joint_velocities={},
            tracking_confidence=1.0,
        )
        ok = self.safety.reset_estop(scene, last_human)
        if ok:
            self.decision_engine.task_state = RobotTaskState.RECOVERING
            self.status = "paused"
        return ok
