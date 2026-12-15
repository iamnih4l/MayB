"""Articulated upper-body human collaborator model with biomechanical trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class ActorProfile:
    actor_id: str
    arm_scale: float = 1.0
    speed_scale: float = 1.0
    torso_lean_gain: float = 0.12
    elbow_flare: float = 0.08
    noise_std: float = 0.003
    base_pelvis: tuple[float, float, float] = (1.06, 0.0, 0.62)


DEFAULT_ACTORS: dict[str, ActorProfile] = {
    f"actor_{i:02d}": ActorProfile(
        actor_id=f"actor_{i:02d}",
        arm_scale=0.92 + 0.018 * i,
        speed_scale=0.82 + 0.036 * i,
        torso_lean_gain=0.08 + 0.008 * (i % 5),
        elbow_flare=0.05 + 0.01 * (i % 4),
        noise_std=0.002 + 0.0005 * (i % 4),
        base_pelvis=(1.04 + 0.01 * ((i % 3) - 1), 0.02 * ((i % 5) - 2), 0.61 + 0.008 * (i % 3)),
    )
    for i in range(12)
}


def minimum_jerk_blend(u: float) -> float:
    """Flash & Hogan (1985) minimum-jerk time-scaling polynomial in [0, 1]."""
    c = float(np.clip(u, 0.0, 1.0))
    return 10.0 * (c**3) - 15.0 * (c**4) + 6.0 * (c**5)


def solve_two_link_arm_ik(
    shoulder: np.ndarray,
    wrist: np.ndarray,
    upper_len: float,
    forearm_len: float,
    side_sign: float,
    elbow_flare: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute anatomically plausible 3D elbow and clamped wrist positions."""
    vec = wrist - shoulder
    dist = float(np.linalg.norm(vec))
    max_reach = (upper_len + forearm_len) * 0.985
    min_reach = abs(upper_len - forearm_len) + 0.04
    if dist < 1e-6:
        vec = np.array([-0.2, side_sign * 0.05, -0.2], dtype=np.float64)
        dist = float(np.linalg.norm(vec))
    clamped_dist = float(np.clip(dist, min_reach, max_reach))
    dir_vec = vec / dist
    eff_wrist = shoulder + dir_vec * clamped_dist

    # Law of cosines for elbow triangle
    cos_alpha = (upper_len**2 + clamped_dist**2 - forearm_len**2) / (2.0 * upper_len * clamped_dist)
    cos_alpha = float(np.clip(cos_alpha, -1.0, 1.0))
    sin_alpha = float(np.sqrt(max(0.0, 1.0 - cos_alpha**2)))

    # Pole vector points downward (-z) and slightly outward (+side_sign * y)
    pole = np.array([0.05, side_sign * (0.35 + elbow_flare), -1.0], dtype=np.float64)
    pole_perp = pole - np.dot(pole, dir_vec) * dir_vec
    norm_perp = float(np.linalg.norm(pole_perp))
    if norm_perp < 1e-5:
        pole_perp = np.array([0.0, side_sign, 0.0], dtype=np.float64)
        norm_perp = float(np.linalg.norm(pole_perp))
    bend_dir = pole_perp / norm_perp

    elbow = shoulder + dir_vec * (upper_len * cos_alpha) + bend_dir * (upper_len * sin_alpha)
    return elbow, eff_wrist


@dataclass
class HumanAvatarModel:
    """Kinematic upper-body human collaborator capable of variable trajectories and reversals."""

    actor: ActorProfile = field(default_factory=lambda: DEFAULT_ACTORS["actor_00"])
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))

    def __post_init__(self) -> None:
        self.upper_arm_len = 0.30 * self.actor.arm_scale
        self.forearm_len = 0.32 * self.actor.arm_scale
        self.shoulder_half_width = 0.20 * (0.95 + 0.05 * self.actor.arm_scale)
        self.rest_right_wrist = np.array(
            [self.actor.base_pelvis[0] - 0.18, self.actor.base_pelvis[1] + 0.20, 0.68],
            dtype=np.float64,
        )
        self.rest_left_wrist = np.array(
            [self.actor.base_pelvis[0] - 0.18, self.actor.base_pelvis[1] - 0.20, 0.68],
            dtype=np.float64,
        )
        self.right_wrist = self.rest_right_wrist.copy()
        self.left_wrist = self.rest_left_wrist.copy()
        self.gaze_target = np.array([0.68, 0.0, 0.46], dtype=np.float64)
        self.prev_keypoints: dict[str, np.ndarray] | None = None
        self.prev_velocities: dict[str, np.ndarray] | None = None

    def reset(self, actor: ActorProfile | None = None, seed: int | None = None) -> None:
        if actor is not None:
            self.actor = actor
            self.upper_arm_len = 0.30 * self.actor.arm_scale
            self.forearm_len = 0.32 * self.actor.arm_scale
            self.shoulder_half_width = 0.20 * (0.95 + 0.05 * self.actor.arm_scale)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.rest_right_wrist = np.array(
            [self.actor.base_pelvis[0] - 0.18, self.actor.base_pelvis[1] + 0.20, 0.68],
            dtype=np.float64,
        )
        self.rest_left_wrist = np.array(
            [self.actor.base_pelvis[0] - 0.18, self.actor.base_pelvis[1] - 0.20, 0.68],
            dtype=np.float64,
        )
        self.right_wrist = self.rest_right_wrist.copy()
        self.left_wrist = self.rest_left_wrist.copy()
        self.gaze_target = np.array([0.68, 0.0, 0.46], dtype=np.float64)
        self.prev_keypoints = None
        self.prev_velocities = None

    def compute_pose(
        self,
        right_wrist_desired: np.ndarray,
        left_wrist_desired: np.ndarray,
        gaze_target: np.ndarray,
        dt: float = 0.05,
        add_noise: bool = True,
        occluded_joints: list[str] | None = None,
    ) -> dict[str, object]:
        """Compute full articulated upper-body pose, velocities, accelerations, and gaze orientation."""
        pelvis = np.array(self.actor.base_pelvis, dtype=np.float64)

        # Forward lean proportional to how far hands extend across the table
        lead_wrist = right_wrist_desired if right_wrist_desired[0] <= left_wrist_desired[0] else left_wrist_desired
        forward_reach = max(0.0, (pelvis[0] - 0.34) - lead_wrist[0])
        lean_x = float(np.clip(forward_reach * self.actor.torso_lean_gain * 3.0, 0.0, 0.14))
        lean_y = float(np.clip((lead_wrist[1] - pelvis[1]) * 0.10, -0.08, 0.08))

        torso = pelvis + np.array([-lean_x * 0.7, lean_y * 0.7, 0.24], dtype=np.float64)
        head = torso + np.array([-lean_x * 0.4, lean_y * 0.3, 0.21], dtype=np.float64)

        # Facing -x (+y is right arm, -y is left arm)
        torso_yaw = float(np.arctan2(gaze_target[1] - torso[1], gaze_target[0] - torso[0]))
        right_shoulder = torso + np.array([0.0, self.shoulder_half_width, 0.01], dtype=np.float64)
        left_shoulder = torso + np.array([0.0, -self.shoulder_half_width, 0.01], dtype=np.float64)

        r_elbow, r_wrist = solve_two_link_arm_ik(
            right_shoulder, right_wrist_desired, self.upper_arm_len, self.forearm_len, 1.0, self.actor.elbow_flare
        )
        l_elbow, l_wrist = solve_two_link_arm_ik(
            left_shoulder, left_wrist_desired, self.upper_arm_len, self.forearm_len, -1.0, self.actor.elbow_flare
        )

        self.right_wrist = r_wrist
        self.left_wrist = l_wrist
        self.gaze_target = np.asarray(gaze_target, dtype=np.float64)

        gaze_vec = self.gaze_target - head
        gaze_norm = float(np.linalg.norm(gaze_vec))
        gaze_unit = gaze_vec / max(gaze_norm, 1e-6)
        pitch_rad = float(np.arcsin(np.clip(gaze_unit[2], -1.0, 1.0)))

        raw_kps: dict[str, np.ndarray] = {
            "pelvis": pelvis,
            "torso": torso,
            "head": head,
            "right_shoulder": right_shoulder,
            "right_elbow": r_elbow,
            "right_wrist": r_wrist,
            "left_shoulder": left_shoulder,
            "left_elbow": l_elbow,
            "left_wrist": l_wrist,
        }

        if add_noise and self.actor.noise_std > 0:
            for k in raw_kps:
                raw_kps[k] = raw_kps[k] + self.rng.normal(0.0, self.actor.noise_std, size=3)

        occluded = set(occluded_joints or [])
        dt_safe = max(dt, 1e-4)
        velocities: dict[str, list[float]] = {}
        accelerations: dict[str, list[float]] = {}
        for name, pos in raw_kps.items():
            if self.prev_keypoints is not None and name in self.prev_keypoints:
                vel = (pos - self.prev_keypoints[name]) / dt_safe
            else:
                vel = np.zeros(3, dtype=np.float64)
            if self.prev_velocities is not None and name in self.prev_velocities:
                acc = (vel - self.prev_velocities[name]) / dt_safe
            else:
                acc = np.zeros(3, dtype=np.float64)
            velocities[name] = [round(float(v), 5) for v in vel]
            accelerations[name] = [round(float(a), 5) for a in acc]
            if self.prev_velocities is None:
                self.prev_velocities = {}
            self.prev_velocities[name] = vel

        self.prev_keypoints = {k: v.copy() for k, v in raw_kps.items()}

        kp_out = {k: [round(float(x), 5) for x in v] for k, v in raw_kps.items()}
        conf = max(0.35, 1.0 - 0.18 * len(occluded))

        return {
            "keypoints": kp_out,
            "hand_position": {
                "right": kp_out["right_wrist"],
                "left": kp_out["left_wrist"],
            },
            "body_orientation": {
                "yaw_rad": round(torso_yaw, 5),
                "pitch_rad": round(pitch_rad, 5),
                "gaze_x": round(float(gaze_unit[0]), 5),
                "gaze_y": round(float(gaze_unit[1]), 5),
                "gaze_z": round(float(gaze_unit[2]), 5),
            },
            "joint_velocities": velocities,
            "joint_accelerations": accelerations,
            "tracking_confidence": round(conf, 4),
            "occluded_joints": sorted(occluded),
        }
