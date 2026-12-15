"""Unit tests for human perception and causal behavioral feature extraction."""

from __future__ import annotations

import numpy as np

from src.common.schemas import ObjectState, Pose3D, SceneState
from src.perception.features import FEATURE_DIM, FEATURE_NAMES, TemporalWindowBuffer, extract_frame_features
from src.perception.tracker import PerceptionEngine
from src.simulation.human_avatar import HumanAvatarModel


def _dummy_scene() -> SceneState:
    return SceneState(
        timestamp=0.5,
        step_index=10,
        robot_qpos=[0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785],
        robot_qvel=[0.0] * 7,
        gripper_opening=0.08,
        ee_pose=Pose3D(position=[0.35, 0.0, 0.65]),
        objects={
            "screwdriver": ObjectState(name="screwdriver", position=[0.42, -0.24, 0.45]),
            "red_component": ObjectState(name="red_component", position=[0.34, 0.24, 0.455]),
            "blue_component": ObjectState(name="blue_component", position=[0.38, 0.32, 0.455]),
            "tool_container": ObjectState(name="tool_container", position=[0.36, -0.34, 0.46]),
            "assembly_platform": ObjectState(name="assembly_platform", position=[0.74, 0.0, 0.45]),
        },
        human_robot_min_distance_m=0.62,
    )


def test_feature_dim_consistency() -> None:
    assert len(FEATURE_NAMES) == FEATURE_DIM == 70


def test_perception_and_sliding_window_pipeline() -> None:
    avatar = HumanAvatarModel()
    engine = PerceptionEngine()
    buf = TemporalWindowBuffer(window_size=30)
    scene = _dummy_scene()

    for i in range(10):
        obs = avatar.compute_pose(
            right_wrist_desired=np.array([0.85 - 0.03 * i, 0.25, 0.65]),
            left_wrist_desired=np.array([0.88, -0.20, 0.68]),
            gaze_target=np.array([0.38, 0.32, 0.455]),
            dt=0.05,
            add_noise=False,
            occluded_joints=["right_wrist"] if i == 5 else None,
        )
        raw = {"timestamp": i * 0.05, "frame_index": i, "person_id": "human_01", **obs}
        human = engine.process_observation(raw, scene, dt=0.05)
        if i == 5:
            assert human.tracking_confidence < 1.0
            assert "right_wrist" in human.occluded_joints
        win = buf.push(human, scene, dt=0.05)
        assert win.shape == (30, FEATURE_DIM)
        assert np.all(np.isfinite(win))

    feat, dists = extract_frame_features(human, scene)
    assert feat.shape == (FEATURE_DIM,)
    assert "blue_component" in dists
