"""Independent Safety Supervisor for simulation-only 7-DOF collaborative control.

This module intentionally has zero dependency on the intention prediction
model or its confidence scores. Every motion command must pass physical,
kinematic, workspace, collision, and human-separation checks before execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

from src.common.config import MayBConfig, load_config
from src.common.logging_utils import get_logger
from src.common.schemas import HumanState, SafetyValidationResult, SceneState

logger = get_logger("mayb.safety")

# Official Franka Emika Panda 7-DOF joint limits (radians)
PANDA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
PANDA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)


@dataclass
class SafetySupervisor:
    """Enforces physical safety invariants independently of AI predictions."""

    config: MayBConfig = field(default_factory=load_config)
    estop_active: bool = False
    intervention_count: int = 0
    _prev_cmd_qvel: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float64))
    _last_violation_reasons: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        safety_cfg = self.config.safety
        bounds = safety_cfg.get("workspace_bounds", {})
        self.bounds_x = tuple(bounds.get("x", [0.08, 0.88]))
        self.bounds_y = tuple(bounds.get("y", [-0.62, 0.62]))
        self.bounds_z = tuple(bounds.get("z", [0.43, 1.18]))
        self.min_human_sep = float(safety_cfg.get("min_human_separation_m", 0.24))
        self.slow_zone_sep = float(safety_cfg.get("slow_zone_separation_m", 0.40))
        self.max_jvel = np.array(
            safety_cfg.get("max_joint_vel_rad_s", [2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5]),
            dtype=np.float64,
        )
        self.max_jacc = np.array(
            safety_cfg.get("max_joint_acc_rad_s2", [8.0, 8.0, 8.0, 8.0, 10.0, 10.0, 10.0]),
            dtype=np.float64,
        )
        self.max_ee_speed = float(safety_cfg.get("max_ee_speed_m_s", 0.85))
        self.home_qpos = np.array(
            self.config.simulation.get("home_qpos", [0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785]),
            dtype=np.float64,
        )

    def trigger_estop(self, reason: str = "manual_estop") -> None:
        if not self.estop_active:
            self.intervention_count += 1
        self.estop_active = True
        self._last_violation_reasons = [reason]
        logger.warning("Emergency stop triggered", extra={"extra_fields": {"reason": reason}})

    def reset_estop(self, scene: SceneState, human: HumanState) -> bool:
        """Attempt recovery only when human separation is outside critical threshold."""
        min_dist = self.compute_human_robot_distance(scene, human)
        if min_dist < self.min_human_sep:
            logger.warning(
                "E-stop reset denied due to human proximity",
                extra={"extra_fields": {"min_dist_m": min_dist}},
            )
            return False
        self.estop_active = False
        self._prev_cmd_qvel = np.zeros(7, dtype=np.float64)
        self._last_violation_reasons = []
        logger.info("Emergency stop cleared and system entering recovery")
        return True

    def reset_counters(self) -> None:
        self.estop_active = False
        self.intervention_count = 0
        self._prev_cmd_qvel = np.zeros(7, dtype=np.float64)
        self._last_violation_reasons = []

    def sync_commanded_velocity(self, qvel: Sequence[float] | None = None) -> None:
        """Synchronize internal velocity reference after simulator resets or mode switches."""
        if qvel is None:
            self._prev_cmd_qvel = np.zeros(7, dtype=np.float64)
        else:
            self._prev_cmd_qvel = np.asarray(qvel, dtype=np.float64).copy()

    def compute_human_robot_distance(self, scene: SceneState, human: HumanState) -> float:
        """Compute minimum Euclidean distance between robot link/EE points and human upper-body keypoints."""
        robot_pts = [np.asarray(scene.ee_pose.position, dtype=np.float64)]
        for pos in scene.joint_link_positions.values():
            robot_pts.append(np.asarray(pos, dtype=np.float64))

        human_pts = [np.asarray(pt, dtype=np.float64) for pt in human.keypoints.values()]
        if not human_pts:
            return float(scene.human_robot_min_distance_m)

        r_arr = np.stack(robot_pts, axis=0)
        h_arr = np.stack(human_pts, axis=0)
        dists = np.linalg.norm(r_arr[:, None, :] - h_arr[None, :, :], axis=-1)
        return float(np.min(dists))

    def validate_command(
        self,
        scene: SceneState,
        human: HumanState,
        target_qpos: Sequence[float],
        dt: float = 0.05,
        ee_target_pos: Sequence[float] | None = None,
        collision_fn: Callable[[np.ndarray], bool] | None = None,
        stationary_handover: bool = False,
    ) -> SafetyValidationResult:
        """Validate a proposed joint command against all physical and HRI safety limits."""
        violations: list[str] = []
        q_target = np.asarray(target_qpos, dtype=np.float64)
        q_curr = np.asarray(scene.robot_qpos, dtype=np.float64)

        if self.estop_active:
            violations.append("emergency_stop_active")

        if q_target.shape != (7,) or not np.all(np.isfinite(q_target)):
            violations.append("invalid_target_joint_vector")

        if np.any(q_target < PANDA_Q_MIN) or np.any(q_target > PANDA_Q_MAX):
            violations.append("joint_position_limit_exceeded")

        dt_safe = max(dt, 1e-4)
        cmd_qvel = (q_target - q_curr) / dt_safe
        meas_qvel = np.asarray(scene.robot_qvel, dtype=np.float64)
        if np.any(np.abs(meas_qvel) > self.max_jvel * 1.15) or np.any(np.abs(cmd_qvel) > self.max_jvel * 1.35):
            violations.append("joint_velocity_limit_exceeded")

        cmd_qacc = (cmd_qvel - self._prev_cmd_qvel) / dt_safe
        if np.any(np.abs(cmd_qacc) > self.max_jacc * 2.2):
            violations.append("joint_acceleration_limit_exceeded")

        ee_pos = np.asarray(
            ee_target_pos if ee_target_pos is not None else scene.ee_pose.position,
            dtype=np.float64,
        )
        if not (
            self.bounds_x[0] <= ee_pos[0] <= self.bounds_x[1]
            and self.bounds_y[0] <= ee_pos[1] <= self.bounds_y[1]
            and self.bounds_z[0] <= ee_pos[2] <= self.bounds_z[1]
        ):
            violations.append("workspace_boundary_violation")

        ee_speed = float(np.linalg.norm(np.asarray(scene.ee_velocity, dtype=np.float64)))
        if ee_speed > self.max_ee_speed * 1.25:
            violations.append("end_effector_speed_limit_exceeded")

        if collision_fn is not None and q_target.shape == (7,) and np.all(np.isfinite(q_target)):
            if collision_fn(q_target):
                violations.append("predicted_collision_detected")

        human_sep = min(
            float(scene.human_robot_min_distance_m),
            self.compute_human_robot_distance(scene, human),
        )
        eff_min_sep = 0.14 if stationary_handover else self.min_human_sep
        speed_scale = 1.0
        if human_sep < eff_min_sep:
            violations.append(f"human_separation_violation:{human_sep:.3f}m")
            speed_scale = 0.0
        elif human_sep < self.slow_zone_sep:
            ratio = (human_sep - eff_min_sep) / max(self.slow_zone_sep - eff_min_sep, 1e-6)
            speed_scale = float(np.clip(0.25 + 0.75 * ratio, 0.25, 1.0))

        is_safe = len(violations) == 0
        if not is_safe:
            if violations != self._last_violation_reasons:
                self.intervention_count += 1
                logger.warning(
                    "Safety intervention triggered",
                    extra={"extra_fields": {"violations": violations, "human_sep": human_sep}},
                )
            self._last_violation_reasons = list(violations)
            # Physically safe_filtered_step freezes the actuators (actual command step = 0).
            # Decay _prev_cmd_qvel within braking deceleration limits toward zero so a halt
            # does not remain permanently latched by stale pre-stop velocity.
            brake_step = self.max_jacc * 1.5 * dt_safe
            self._prev_cmd_qvel = np.sign(self._prev_cmd_qvel) * np.maximum(
                0.0, np.abs(self._prev_cmd_qvel) - brake_step
            )
            recommended = "estop_halt" if self.estop_active else "hold_and_retract_to_home"
        else:
            self._last_violation_reasons = []
            self._prev_cmd_qvel = cmd_qvel * speed_scale
            recommended = "slow_zone_monitored" if speed_scale < 1.0 else "none"

        return SafetyValidationResult(
            timestamp=scene.timestamp,
            is_safe=is_safe,
            estop_active=self.estop_active,
            human_separation_m=round(human_sep, 4),
            speed_scale=round(speed_scale, 4),
            violations=violations,
            recommended_recovery=recommended,
        )

    def safe_filtered_step(
        self,
        current_qpos: Sequence[float],
        desired_qpos: Sequence[float],
        validation: SafetyValidationResult,
        dt: float = 0.05,
    ) -> np.ndarray:
        """Apply speed scaling, velocity clamping, and joint limits or freeze on unsafe validation."""
        q_curr = np.asarray(current_qpos, dtype=np.float64)
        if not validation.is_safe or validation.estop_active:
            return q_curr.copy()
        q_des = np.asarray(desired_qpos, dtype=np.float64)
        delta = (q_des - q_curr) * validation.speed_scale
        max_step = self.max_jvel * max(dt, 1e-4) * validation.speed_scale
        delta = np.clip(delta, -max_step, max_step)
        q_out = np.clip(q_curr + delta, PANDA_Q_MIN, PANDA_Q_MAX)
        return q_out

    def compute_recovery_step(self, current_qpos: Sequence[float], dt: float = 0.05) -> np.ndarray:
        """Compute one bounded step back toward the safe home configuration."""
        q_curr = np.asarray(current_qpos, dtype=np.float64)
        delta = self.home_qpos - q_curr
        max_step = 0.5 * self.max_jvel * max(dt, 1e-4)
        step = np.clip(delta, -max_step, max_step)
        return np.clip(q_curr + step, PANDA_Q_MIN, PANDA_Q_MAX)
