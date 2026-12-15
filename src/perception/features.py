"""Causal behavioral feature extraction from validated HumanState and SceneState."""

from __future__ import annotations

from collections import deque
import numpy as np

from src.common.schemas import HumanState, INTERACTIVE_OBJECTS, SceneState

UPPER_BODY_JOINTS: tuple[str, ...] = (
    "torso",
    "head",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
)

FEATURE_DIM = 70

FEATURE_NAMES: list[str] = (
    [f"kp_{j}_{ax}" for j in UPPER_BODY_JOINTS for ax in ("x", "y", "z")]
    + ["rw_vx", "rw_vy", "rw_vz", "rw_speed", "rw_acc_norm", "rw_table_clearance"]
    + ["lw_vx", "lw_vy", "lw_vz", "lw_speed", "lw_acc_norm", "bimanual_dist"]
    + ["torso_sin_yaw", "torso_cos_yaw", "head_pitch", "gaze_x", "gaze_y", "gaze_z", "tracking_conf"]
    + [
        f"obj_{obj.value}_{metric}"
        for obj in INTERACTIVE_OBJECTS
        for metric in ("r_dist", "l_dist", "approach_rate", "vel_align", "gaze_align")
    ]
    + ["obs_platform_fill_ratio", "obs_handover_occupied"]
)


def extract_frame_features(
    human: HumanState,
    scene: SceneState,
    prev_obj_distances: dict[str, float] | None = None,
    dt: float = 0.05,
    table_z: float = 0.42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Extract a 70-D causal feature vector strictly from observable state at time t."""
    vec: list[float] = []
    pelvis = np.asarray(human.keypoints.get("pelvis", [1.05, 0.0, 0.62]), dtype=np.float64)

    for joint in UPPER_BODY_JOINTS:
        pt = np.asarray(human.keypoints.get(joint, pelvis), dtype=np.float64)
        rel = pt - pelvis
        vec.extend([float(rel[0]), float(rel[1]), float(rel[2])])

    rw = np.asarray(human.hand_position.get("right", human.keypoints.get("right_wrist", pelvis)), dtype=np.float64)
    lw = np.asarray(human.hand_position.get("left", human.keypoints.get("left_wrist", pelvis)), dtype=np.float64)
    rw_vel = np.asarray(human.joint_velocities.get("right_wrist", [0.0, 0.0, 0.0]), dtype=np.float64)
    lw_vel = np.asarray(human.joint_velocities.get("left_wrist", [0.0, 0.0, 0.0]), dtype=np.float64)
    rw_acc = np.asarray(human.joint_accelerations.get("right_wrist", [0.0, 0.0, 0.0]), dtype=np.float64)
    lw_acc = np.asarray(human.joint_accelerations.get("left_wrist", [0.0, 0.0, 0.0]), dtype=np.float64)

    rw_speed = float(np.linalg.norm(rw_vel))
    lw_speed = float(np.linalg.norm(lw_vel))
    rw_acc_norm = float(np.clip(np.linalg.norm(rw_acc), 0.0, 15.0)) / 15.0
    lw_acc_norm = float(np.clip(np.linalg.norm(lw_acc), 0.0, 15.0)) / 15.0
    rw_clearance = float(rw[2] - table_z)
    bimanual_dist = float(np.linalg.norm(rw - lw))

    vec.extend([float(rw_vel[0]), float(rw_vel[1]), float(rw_vel[2]), rw_speed, rw_acc_norm, rw_clearance])
    vec.extend([float(lw_vel[0]), float(lw_vel[1]), float(lw_vel[2]), lw_speed, lw_acc_norm, bimanual_dist])

    ori = human.body_orientation
    yaw = float(ori.get("yaw_rad", np.pi))
    pitch = float(ori.get("pitch_rad", 0.0))
    gaze = np.array([ori.get("gaze_x", -1.0), ori.get("gaze_y", 0.0), ori.get("gaze_z", 0.0)], dtype=np.float64)
    gaze_norm = float(np.linalg.norm(gaze))
    gaze_unit = gaze / max(gaze_norm, 1e-6)
    head = np.asarray(human.keypoints.get("head", pelvis + np.array([0.0, 0.0, 0.44])), dtype=np.float64)

    vec.extend([
        float(np.sin(yaw)),
        float(np.cos(yaw)),
        pitch,
        float(gaze_unit[0]),
        float(gaze_unit[1]),
        float(gaze_unit[2]),
        float(human.tracking_confidence),
    ])

    new_distances: dict[str, float] = {}
    dt_safe = max(dt, 1e-4)
    rw_dir = rw_vel / max(rw_speed, 1e-6) if rw_speed > 0.03 else np.zeros(3, dtype=np.float64)

    for obj_enum in INTERACTIVE_OBJECTS:
        name = obj_enum.value
        obj_state = scene.objects.get(name)
        if obj_state is not None:
            obj_pos = np.asarray(obj_state.position, dtype=np.float64)
        else:
            obj_pos = np.array([0.5, 0.0, 0.45], dtype=np.float64)

        to_obj_r = obj_pos - rw
        r_dist = float(np.linalg.norm(to_obj_r))
        l_dist = float(np.linalg.norm(obj_pos - lw))
        new_distances[name] = r_dist

        prev_d = prev_obj_distances.get(name, r_dist) if prev_obj_distances else r_dist
        approach_rate = float(np.clip((prev_d - r_dist) / dt_safe, -2.5, 2.5)) / 2.5

        if rw_speed > 0.03 and r_dist > 1e-5:
            vel_align = float(np.dot(rw_dir, to_obj_r / r_dist))
        else:
            vel_align = 0.0

        to_obj_head = obj_pos - head
        h_dist = float(np.linalg.norm(to_obj_head))
        gaze_align = float(np.dot(gaze_unit, to_obj_head / max(h_dist, 1e-6)))

        vec.extend([r_dist, l_dist, approach_rate, vel_align, gaze_align])

    platform_count = sum(1 for obj in scene.objects.values() if obj.on_platform)
    handover_occupied = 1.0 if any(obj.in_handover_zone for obj in scene.objects.values()) else 0.0
    vec.extend([float(platform_count) / 4.0, handover_occupied])

    arr = np.asarray(vec, dtype=np.float32)
    assert arr.shape == (FEATURE_DIM,), f"Expected {FEATURE_DIM} features, got {arr.shape}"
    return arr, new_distances


class TemporalWindowBuffer:
    """Fixed-length causal sliding observation window with cold-start replication."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._buffer: deque[np.ndarray] = deque(maxlen=window_size)
        self._prev_obj_distances: dict[str, float] | None = None
        self.observed_frames = 0

    def reset(self) -> None:
        self._buffer.clear()
        self._prev_obj_distances = None
        self.observed_frames = 0

    def push(self, human: HumanState, scene: SceneState, dt: float = 0.05) -> np.ndarray:
        feat, new_dists = extract_frame_features(
            human=human,
            scene=scene,
            prev_obj_distances=self._prev_obj_distances,
            dt=dt,
        )
        self._prev_obj_distances = new_dists
        self._buffer.append(feat)
        self.observed_frames += 1
        return self.get_window()

    def get_window(self) -> np.ndarray:
        if not self._buffer:
            return np.zeros((self.window_size, FEATURE_DIM), dtype=np.float32)
        items = list(self._buffer)
        if len(items) < self.window_size:
            pad_count = self.window_size - len(items)
            items = [items[0].copy() for _ in range(pad_count)] + items
        return np.stack(items, axis=0)
