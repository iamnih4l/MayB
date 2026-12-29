"""Unit tests for the independent SafetySupervisor."""

from __future__ import annotations

import numpy as np

from src.common.schemas import HumanState, ObjectState, Pose3D, SceneState
from src.safety.supervisor import PANDA_Q_MAX, SafetySupervisor


def _make_scene(
    qpos: list[float] | None = None,
    ee_pos: list[float] | None = None,
    min_dist: float = 0.65,
) -> SceneState:
    return SceneState(
        timestamp=1.0,
        step_index=20,
        robot_qpos=qpos or [0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785],
        robot_qvel=[0.0] * 7,
        gripper_opening=0.08,
        ee_pose=Pose3D(position=ee_pos or [0.42, 0.0, 0.65]),
        ee_velocity=[0.0, 0.0, 0.0],
        objects={
            "blue_component": ObjectState(name="blue_component", position=[0.38, 0.32, 0.455]),
        },
        human_robot_min_distance_m=min_dist,
        joint_link_positions={"link4": [0.22, 0.0, 0.68], "ee": ee_pos or [0.42, 0.0, 0.65]},
    )


def _make_human(right_wrist: list[float] | None = None) -> HumanState:
    rw = right_wrist or [0.92, 0.22, 0.70]
    return HumanState(
        timestamp=1.0,
        frame_index=20,
        keypoints={
            "pelvis": [1.05, 0.0, 0.62],
            "torso": [1.04, 0.0, 0.85],
            "head": [1.02, 0.0, 1.06],
            "right_shoulder": [1.04, 0.20, 0.86],
            "right_elbow": [0.98, 0.22, 0.72],
            "right_wrist": rw,
            "left_shoulder": [1.04, -0.20, 0.86],
            "left_elbow": [0.98, -0.22, 0.72],
            "left_wrist": [0.92, -0.22, 0.70],
        },
        hand_position={"right": rw, "left": [0.92, -0.22, 0.70]},
        body_orientation={"yaw_rad": 3.14, "pitch_rad": 0.0, "gaze_x": -1.0, "gaze_y": 0.0, "gaze_z": -0.2},
        joint_velocities={"right_wrist": [0.0, 0.0, 0.0], "left_wrist": [0.0, 0.0, 0.0]},
        tracking_confidence=1.0,
    )


def test_safety_allows_nominal_motion() -> None:
    sup = SafetySupervisor()
    scene = _make_scene()
    human = _make_human()
    res = sup.validate_command(scene, human, scene.robot_qpos, dt=0.05)
    assert res.is_safe is True
    assert res.speed_scale == 1.0
    assert res.violations == []


def test_safety_halts_on_human_proximity_violation() -> None:
    sup = SafetySupervisor()
    scene = _make_scene(ee_pos=[0.50, 0.0, 0.60], min_dist=0.18)
    human = _make_human(right_wrist=[0.55, 0.05, 0.60])
    res = sup.validate_command(scene, human, scene.robot_qpos, dt=0.05)
    assert res.is_safe is False
    assert res.speed_scale == 0.0
    assert any("human_separation_violation" in v for v in res.violations)
    assert sup.intervention_count == 1


def test_safety_scales_speed_in_slow_zone() -> None:
    sup = SafetySupervisor()
    scene = _make_scene(ee_pos=[0.50, 0.0, 0.60], min_dist=0.32)
    human = _make_human(right_wrist=[0.82, 0.0, 0.60])
    res = sup.validate_command(scene, human, scene.robot_qpos, dt=0.05)
    assert res.is_safe is True
    assert 0.25 <= res.speed_scale < 1.0


def test_safety_rejects_joint_and_workspace_violations() -> None:
    sup = SafetySupervisor()
    scene = _make_scene()
    human = _make_human()
    bad_q = list(PANDA_Q_MAX + 0.2)
    res = sup.validate_command(scene, human, bad_q, dt=0.05, ee_target_pos=[0.4, 0.0, 0.20])
    assert res.is_safe is False
    assert "joint_position_limit_exceeded" in res.violations
    assert "workspace_boundary_violation" in res.violations


def test_safety_estop_blocks_and_recovers_only_when_clear() -> None:
    sup = SafetySupervisor()
    scene_close = _make_scene(ee_pos=[0.50, 0.0, 0.60], min_dist=0.15)
    human_close = _make_human(right_wrist=[0.52, 0.0, 0.60])
    sup.trigger_estop("operator_test")
    res = sup.validate_command(scene_close, human_close, scene_close.robot_qpos)
    assert res.is_safe is False
    assert res.estop_active is True
    assert sup.reset_estop(scene_close, human_close) is False

    scene_far = _make_scene(ee_pos=[0.42, 0.0, 0.65], min_dist=0.65)
    human_far = _make_human(right_wrist=[0.95, 0.20, 0.70])
    assert sup.reset_estop(scene_far, human_far) is True
    step = sup.compute_recovery_step(np.array(scene_far.robot_qpos), dt=0.05)
    assert step.shape == (7,)


def test_safety_halt_decelerates_velocity_ref_without_latching_abort() -> None:
    sup = SafetySupervisor()
    scene = _make_scene()
    human_far = _make_human()
    sup.sync_commanded_velocity([1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Proximity hazard freezes robot; holding at qpos must smoothly decay _prev_cmd_qvel
    # so once hazard clears the robot is never permanently latched in joint_acceleration_limit_exceeded.
    human_close_scene = _make_scene(min_dist=0.15)
    human_close = _make_human(right_wrist=[0.46, 0.0, 0.62])
    r1 = sup.validate_command(human_close_scene, human_close, scene.robot_qpos, dt=0.05)
    assert r1.is_safe is False

    for _ in range(4):
        r = sup.validate_command(scene, human_far, scene.robot_qpos, dt=0.05)
        if r.is_safe:
            break
    assert r.is_safe is True
    assert r.violations == []
