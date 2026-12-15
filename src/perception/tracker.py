"""Human & object perception tracker producing validated HumanState representations."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.common.schemas import HumanState, INTERACTIVE_OBJECTS, SceneState


class PerceptionEngine:
    """Maintains temporal pose smoothing, occlusion fallback, and interaction tracking."""

    def __init__(self, ema_alpha: float = 0.72) -> None:
        self.ema_alpha = ema_alpha
        self._smoothed_keypoints: dict[str, np.ndarray] = {}
        self._prev_keypoints: dict[str, np.ndarray] = {}
        self._prev_velocities: dict[str, np.ndarray] = {}
        self._prev_obj_distances: dict[str, float] = {}

    def reset(self) -> None:
        self._smoothed_keypoints.clear()
        self._prev_keypoints.clear()
        self._prev_velocities.clear()
        self._prev_obj_distances.clear()

    def process_observation(
        self,
        raw_obs: dict[str, Any],
        scene: SceneState,
        dt: float = 0.05,
        source: str = "simulation",
    ) -> HumanState:
        """Convert raw simulation/webcam keypoints into a temporally filtered HumanState."""
        raw_kps: dict[str, list[float]] = raw_obs.get("keypoints", {})
        occluded = set(raw_obs.get("occluded_joints", []))
        smoothed_kps: dict[str, list[float]] = {}
        velocities: dict[str, list[float]] = {}
        accelerations: dict[str, list[float]] = {}
        dt_safe = max(dt, 1e-4)

        for name, coords in raw_kps.items():
            curr = np.asarray(coords, dtype=np.float64)
            if name in occluded and name in self._smoothed_keypoints:
                # Kinematic constant-velocity hold during partial occlusion
                prev_vel = self._prev_velocities.get(name, np.zeros(3, dtype=np.float64))
                filtered = self._smoothed_keypoints[name] + 0.5 * prev_vel * dt_safe
            elif name in self._smoothed_keypoints:
                filtered = self.ema_alpha * curr + (1.0 - self.ema_alpha) * self._smoothed_keypoints[name]
            else:
                filtered = curr

            prev = self._prev_keypoints.get(name, filtered)
            vel = (filtered - prev) / dt_safe
            prev_vel = self._prev_velocities.get(name, vel)
            acc = (vel - prev_vel) / dt_safe

            self._smoothed_keypoints[name] = filtered
            self._prev_keypoints[name] = filtered.copy()
            self._prev_velocities[name] = vel

            smoothed_kps[name] = [round(float(x), 5) for x in filtered]
            velocities[name] = [round(float(v), 5) for v in vel]
            accelerations[name] = [round(float(a), 5) for a in acc]

        rw = np.asarray(smoothed_kps.get("right_wrist", [0.9, 0.2, 0.68]), dtype=np.float64)
        lw = np.asarray(smoothed_kps.get("left_wrist", [0.9, -0.2, 0.68]), dtype=np.float64)

        obj_distances: dict[str, float] = {}
        interactions: list[dict[str, Any]] = []
        for obj_enum in INTERACTIVE_OBJECTS:
            obj_name = obj_enum.value
            obj = scene.objects.get(obj_name)
            if obj is None:
                continue
            pos = np.asarray(obj.position, dtype=np.float64)
            d_right = float(np.linalg.norm(pos - rw))
            d_left = float(np.linalg.norm(pos - lw))
            d_min = min(d_right, d_left)
            obj_distances[obj_name] = round(d_min, 4)

            prev_d = self._prev_obj_distances.get(obj_name, d_min)
            approach_speed = (prev_d - d_min) / dt_safe
            self._prev_obj_distances[obj_name] = d_min

            if obj.is_held_by_human:
                interactions.append({"object": obj_name, "type": "holding", "distance_m": round(d_min, 4)})
            elif d_min < 0.22:
                interactions.append({"object": obj_name, "type": "proximal", "distance_m": round(d_min, 4)})
            elif approach_speed > 0.08 and d_min < 0.72:
                interactions.append(
                    {
                        "object": obj_name,
                        "type": "approaching",
                        "distance_m": round(d_min, 4),
                        "approach_speed_m_s": round(approach_speed, 4),
                    }
                )

        base_conf = float(raw_obs.get("tracking_confidence", 1.0))
        effective_conf = float(np.clip(base_conf * (1.0 - 0.12 * len(occluded)), 0.15, 1.0))

        return HumanState(
            timestamp=float(raw_obs.get("timestamp", scene.timestamp)),
            frame_index=int(raw_obs.get("frame_index", scene.step_index)),
            person_id=str(raw_obs.get("person_id", "human_01")),
            source="webcam" if source == "webcam" else "simulation",
            keypoints=smoothed_kps,
            hand_position={
                "right": smoothed_kps.get("right_wrist", [0.9, 0.2, 0.68]),
                "left": smoothed_kps.get("left_wrist", [0.9, -0.2, 0.68]),
            },
            hand_landmarks=raw_obs.get("hand_landmarks", {}),
            body_orientation=raw_obs.get(
                "body_orientation",
                {"yaw_rad": 3.14, "pitch_rad": 0.0, "gaze_x": -1.0, "gaze_y": 0.0, "gaze_z": -0.2},
            ),
            joint_velocities=velocities,
            joint_accelerations=accelerations,
            object_distances=obj_distances,
            object_interactions=interactions,
            tracking_confidence=round(effective_conf, 4),
            occluded_joints=sorted(occluded),
            gesture=str(raw_obs.get("gesture", "none")),
            aim_target=str(raw_obs.get("aim_target", "none")),
            locked_target=raw_obs.get("locked_target"),
        )
