"""Optional local-only webcam perception backend using OpenCV and MediaPipe.

Privacy guarantee: All frames are processed transiently in-memory; no video or
image buffers are persisted to disk or transmitted to external networks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.common.logging_utils import get_logger

logger = get_logger("aura.perception.webcam")


@dataclass
class CameraCalibration:
    """Maps normalized webcam coordinates into workstation metric frame."""

    fx: float = 640.0
    fy: float = 640.0
    cx: float = 320.0
    cy: float = 240.0
    table_origin: np.ndarray = field(default_factory=lambda: np.array([1.05, 0.0, 0.78], dtype=np.float64))
    scale_xy: float = 0.75
    scale_z: float = 0.65


class WebcamPerceptionSource:
    """Optional real-time local webcam pose & hand tracker (MediaPipe + OpenCV)."""

    def __init__(self, camera_index: int = 0, calibration: CameraCalibration | None = None) -> None:
        self.camera_index = camera_index
        self.calibration = calibration or CameraCalibration()
        self._cap: Any = None
        self._pose: Any = None
        self._hands: Any = None
        self._cv2: Any = None
        self._mp: Any = None
        self._frame_idx = 0
        self._active = False

    def start(self) -> bool:
        try:
            import cv2
            import mediapipe as mp

            self._cv2 = cv2
            self._mp = mp
        except Exception as exc:
            logger.warning("OpenCV/MediaPipe unavailable for webcam mode", extra={"extra_fields": {"error": str(exc)}})
            return False

        cap = self._cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            logger.warning("No local webcam detected", extra={"extra_fields": {"camera_index": self.camera_index}})
            cap.release()
            return False

        self._cap = cap
        if hasattr(self._mp, "solutions"):
            self._pose = self._mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            self._hands = self._mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.55,
                min_tracking_confidence=0.55,
            )
        self._active = True
        self._frame_idx = 0
        logger.info("Local webcam perception started (zero retention mode)")
        return True

    def stop(self) -> None:
        self._active = False
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _landmark_to_workstation(self, lm: Any) -> list[float]:
        # Map camera image x (left-right -> y), y (up-down -> z), z (depth -> -x toward table)
        origin = self.calibration.table_origin
        wx = float(origin[0] + np.clip(lm.z, -0.6, 0.4) * 0.65)
        wy = float(origin[1] + (0.5 - lm.x) * self.calibration.scale_xy)
        wz = float(origin[2] + (0.5 - lm.y) * self.calibration.scale_z)
        return [round(wx, 4), round(wy, 4), round(wz, 4)]

    def read_observation(self, timestamp: float) -> dict[str, Any] | None:
        if not self._active or self._cap is None or self._cv2 is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        occluded: list[str] = []
        keypoints: dict[str, list[float]] = {}
        visibilities: list[float] = []

        if self._pose is not None:
            res = self._pose.process(rgb)
            if res.pose_landmarks:
                lms = res.pose_landmarks.landmark
                mapping = {
                    "head": 0,
                    "left_shoulder": 11,
                    "right_shoulder": 12,
                    "left_elbow": 13,
                    "right_elbow": 14,
                    "left_wrist": 15,
                    "right_wrist": 16,
                }
                for name, idx in mapping.items():
                    lm = lms[idx]
                    vis = float(getattr(lm, "visibility", 0.5))
                    visibilities.append(vis)
                    if vis < 0.35:
                        occluded.append(name)
                    keypoints[name] = self._landmark_to_workstation(lm)

                if "left_shoulder" in keypoints and "right_shoulder" in keypoints:
                    ls = np.array(keypoints["left_shoulder"])
                    rs = np.array(keypoints["right_shoulder"])
                    torso = 0.5 * (ls + rs)
                    keypoints["torso"] = [round(float(x), 4) for x in torso]
                    keypoints["pelvis"] = [round(float(torso[0] + 0.04), 4), round(float(torso[1]), 4), round(float(torso[2] - 0.24), 4)]

        hand_landmarks: dict[str, list[list[float]]] = {}
        if self._hands is not None:
            hres = self._hands.process(rgb)
            if hres.multi_hand_landmarks and hres.multi_handedness:
                for h_lms, handed in zip(hres.multi_hand_landmarks, hres.multi_handedness):
                    label = handed.classification[0].label.lower()
                    hand_landmarks[label] = [self._landmark_to_workstation(lm) for lm in h_lms.landmark]

        self._frame_idx += 1
        conf = float(np.mean(visibilities)) if visibilities else 0.25
        return {
            "timestamp": timestamp,
            "frame_index": self._frame_idx - 1,
            "person_id": "human_webcam_01",
            "keypoints": keypoints,
            "hand_landmarks": hand_landmarks,
            "body_orientation": {"yaw_rad": 3.14, "pitch_rad": -0.1, "gaze_x": -1.0, "gaze_y": 0.0, "gaze_z": -0.15},
            "tracking_confidence": round(float(np.clip(conf, 0.1, 1.0)), 4),
            "occluded_joints": occluded,
        }
