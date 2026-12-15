"""Unit tests for human perception and causal behavioral feature extraction."""

from __future__ import annotations

import numpy as np

from src.common.schemas import ObjectState, Pose3D, SceneState
from src.perception.features import FEATURE_DIM, FEATURE_NAMES, TemporalWindowBuffer, extract_frame_features
from src.perception.tracker import PerceptionEngine
from src.perception.webcam_tracker import WebcamPerceptionSource, classify_hand_gesture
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


def test_webcam_perception_projection_and_graceful_missing_camera(monkeypatch) -> None:
    class _StubLm:
        def __init__(self, x: float, y: float, z: float, visibility: float = 0.9) -> None:
            self.x = x
            self.y = y
            self.z = z
            self.visibility = visibility

    src = WebcamPerceptionSource(camera_index=99)
    norm_lms = [_StubLm(0.5, 0.5, 0.0) for _ in range(33)]
    norm_lms[0] = _StubLm(0.48, 0.25, -0.1, 0.95)
    norm_lms[7] = _StubLm(0.54, 0.24, 0.0, 0.9)
    norm_lms[8] = _StubLm(0.44, 0.24, 0.0, 0.9)
    norm_lms[11] = _StubLm(0.62, 0.45, 0.0, 0.95)
    norm_lms[12] = _StubLm(0.38, 0.45, 0.0, 0.95)
    norm_lms[16] = _StubLm(0.34, 0.55, -0.35, 0.92)

    world_lms = [_StubLm(0.0, 0.0, 0.0) for _ in range(33)]
    world_lms[11] = _StubLm(0.18, 0.0, 0.0)
    world_lms[12] = _StubLm(-0.18, 0.0, 0.0)
    world_lms[16] = _StubLm(-0.22, 0.12, -0.45)

    kps, ori, occ, conf = src._project_from_landmarks(norm_lms, world_lms)
    assert set(kps.keys()) >= {"pelvis", "torso", "head", "right_wrist", "left_wrist"}
    assert kps["right_wrist"][0] < kps["torso"][0]
    assert kps["right_wrist"][2] >= 0.45
    assert occ == []
    assert conf > 0.8
    assert -1.0 <= ori["gaze_x"] <= 1.0

    fb = src._fallback_observation(timestamp=0.25)
    assert fb["tracking_confidence"] < 0.35
    monkeypatch.setattr(src, "_open_camera", lambda: None)
    assert src.start() is False
    assert src.last_error is not None


def test_webcam_fist_lock_and_open_palm_unlock() -> None:
    class _StubLm:
        def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 0.9) -> None:
            self.x = x
            self.y = y
            self.z = z
            self.visibility = visibility

    def _make_hand(cx: float, cy: float, closed: bool) -> list[_StubLm]:
        pts = [_StubLm(cx, cy) for _ in range(21)]
        pts[0] = _StubLm(cx, cy + 0.10)
        pts[9] = _StubLm(cx, cy)
        for idx, xoff in ((5, -0.04), (9, 0.0), (13, 0.03), (17, 0.06)):
            pts[idx] = _StubLm(cx + xoff, cy)
        for tip_idx, _, xoff in ((8, 5, -0.04), (12, 9, 0.0), (16, 13, 0.03), (20, 17, 0.06)):
            pts[tip_idx] = _StubLm(cx + xoff, cy + (0.03 if closed else -0.12))
        return pts

    assert classify_hand_gesture([]) == "neutral"
    assert classify_hand_gesture(_make_hand(0.45, 0.50, closed=True)) == "fist"
    assert classify_hand_gesture(_make_hand(0.45, 0.50, closed=False)) == "open_palm"

    src = WebcamPerceptionSource(camera_index=99)
    norm_lms = [_StubLm(0.5, 0.45, 0.0, 0.9) for _ in range(33)]
    norm_lms[11] = _StubLm(0.62, 0.45, 0.0, 0.95)
    norm_lms[12] = _StubLm(0.38, 0.45, 0.0, 0.95)

    # Aiming open hand over the right camera zone selects screwdriver, left selects blue_component
    gesture, aim, _ = src._update_fist_lock_state([_make_hand(0.24, 0.45, closed=False)], norm_lms)
    assert gesture == "open_palm"
    assert aim == "blue_component"
    assert src.locked_target is None

    # Closing fist for 2 consecutive frames over red zone locks onto red_component
    for _ in range(2):
        gesture, aim, _ = src._update_fist_lock_state(
            [_make_hand(0.45, 0.45, closed=True)],
            norm_lms,
            available_targets={"red_component", "blue_component", "screwdriver"},
        )
    assert src.locked_target == "red_component"

    # Once locked, even with hands out of frame or pose fallback, high-confidence locked approach persists
    src._update_fist_lock_state([], norm_lms)
    kps, ori, occ, conf = src._project_from_landmarks(norm_lms, None)
    assert conf >= 0.95
    assert occ == []
    assert kps["right_wrist"][0] < kps["torso"][0]
    assert ori["gaze_x"] < 0.0

    fb_locked = src._fallback_observation(timestamp=1.0)
    assert fb_locked["locked_target"] == "red_component"
    assert fb_locked["tracking_confidence"] >= 0.95

    # Holding open palm for 4 frames releases the fist lock
    for _ in range(4):
        src._update_fist_lock_state([_make_hand(0.45, 0.45, closed=False)], norm_lms)
    assert src.locked_target is None
