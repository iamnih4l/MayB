"""Optional local-only webcam perception backend using OpenCV and MediaPipe Tasks.

Privacy guarantee: All frames are processed transiently in-memory; no video or
image buffers are persisted to disk or transmitted to external networks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.request

import numpy as np

from src.common.config import PROJECT_ROOT
from src.common.logging_utils import get_logger

logger = get_logger("mayb.perception.webcam")

POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
DEFAULT_POSE_MODEL_PATH = PROJECT_ROOT / "models" / "perception" / "pose_landmarker_lite.task"

REST_KEYPOINTS: dict[str, list[float]] = {
    "pelvis": [1.06, 0.0, 0.62],
    "torso": [1.04, 0.0, 0.86],
    "head": [1.02, 0.0, 1.07],
    "right_shoulder": [1.04, 0.2, 0.87],
    "right_elbow": [0.94, 0.24, 0.72],
    "right_wrist": [0.84, 0.2, 0.68],
    "left_shoulder": [1.04, -0.2, 0.87],
    "left_elbow": [0.94, -0.24, 0.72],
    "left_wrist": [0.84, -0.2, 0.68],
}

POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 11),
    (0, 12),
)


@dataclass
class CameraCalibration:
    """Maps MediaPipe metric/normalized camera coordinates into workstation coordinates."""

    torso_anchor: np.ndarray = field(default_factory=lambda: np.array([1.05, 0.0, 0.86], dtype=np.float64))
    reach_gain_x: float = 1.45
    reach_gain_y: float = 1.15
    reach_gain_z: float = 0.38
    table_gaze_pitch: float = -0.80


class WebcamPerceptionSource:
    """Optional real-time local webcam pose tracker using MediaPipe Tasks + OpenCV."""

    def __init__(
        self,
        camera_index: int = 0,
        calibration: CameraCalibration | None = None,
        pose_model_path: Path | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.calibration = calibration or CameraCalibration()
        self.pose_model_path = pose_model_path or DEFAULT_POSE_MODEL_PATH
        self._cap: Any = None
        self._pose_task: Any = None
        self._legacy_pose: Any = None
        self._cv2: Any = None
        self._mp: Any = None
        self._frame_idx = 0
        self._last_ts_ms = 0
        self._active = False
        self._lock = threading.Lock()
        self._latest_preview_jpeg: bytes | None = None
        self._last_valid_obs: dict[str, Any] | None = None
        self.last_error: str | None = None

    def _ensure_pose_model(self) -> Path | None:
        if self.pose_model_path.exists() and self.pose_model_path.stat().st_size > 100_000:
            return self.pose_model_path
        try:
            self.pose_model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(POSE_TASK_URL, self.pose_model_path)
            if self.pose_model_path.exists() and self.pose_model_path.stat().st_size > 100_000:
                return self.pose_model_path
        except Exception as exc:
            logger.warning(
                "Could not fetch MediaPipe PoseLandmarker model bundle",
                extra={"extra_fields": {"error": str(exc)}},
            )
        return None

    def _open_camera(self) -> Any:
        cv2 = self._cv2
        indices = [self.camera_index] + ([1] if self.camera_index == 0 else [])
        for idx in indices:
            backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
            for backend in backends:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                # Flush auto-exposure warmup frames and verify readable output
                frame_ok = False
                for _ in range(4):
                    ok, frm = cap.read()
                    if ok and frm is not None and frm.size > 0:
                        frame_ok = True
                        break
                    time.sleep(0.03)
                if frame_ok:
                    return cap
                cap.release()
        return None

    def start(self) -> bool:
        self.stop()
        self.last_error = None
        try:
            import cv2
            import mediapipe as mp

            self._cv2 = cv2
            self._mp = mp
        except Exception as exc:
            self.last_error = f"OpenCV/MediaPipe import failed: {exc}"
            logger.warning(self.last_error)
            return False

        cap = self._open_camera()
        if cap is None:
            self.last_error = (
                f"No readable local webcam found (index {self.camera_index}). "
                "Check Windows Camera permissions or close apps holding the camera."
            )
            logger.warning(self.last_error)
            return False

        model_loaded = False
        model_path = self._ensure_pose_model()
        if model_path is not None and hasattr(self._mp, "tasks"):
            try:
                from mediapipe.tasks.python import BaseOptions, vision

                options = vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.45,
                    min_pose_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self._pose_task = vision.PoseLandmarker.create_from_options(options)
                model_loaded = True
            except Exception as exc:
                logger.warning("MediaPipe Tasks PoseLandmarker init failed", extra={"extra_fields": {"error": str(exc)}})

        if not model_loaded and hasattr(self._mp, "solutions"):
            try:
                self._legacy_pose = self._mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                model_loaded = True
            except Exception as exc:
                logger.warning("Legacy MediaPipe Pose init failed", extra={"extra_fields": {"error": str(exc)}})

        if not model_loaded:
            cap.release()
            self.last_error = "MediaPipe PoseLandmarker model unavailable and legacy solutions API not present."
            logger.warning(self.last_error)
            return False

        self._cap = cap
        self._active = True
        self._frame_idx = 0
        self._last_ts_ms = 0
        self._latest_preview_jpeg = None
        self._last_valid_obs = None
        logger.info("Local webcam perception started (zero retention mode)")
        return True

    def stop(self) -> None:
        self._active = False
        with self._lock:
            self._latest_preview_jpeg = None
        if self._pose_task is not None:
            try:
                self._pose_task.close()
            except Exception:
                pass
            self._pose_task = None
        if self._legacy_pose is not None:
            try:
                self._legacy_pose.close()
            except Exception:
                pass
            self._legacy_pose = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def get_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_preview_jpeg

    def _encode_preview(
        self,
        bgr_frame: np.ndarray,
        norm_landmarks: list[Any] | None,
        conf: float,
    ) -> None:
        cv2 = self._cv2
        if cv2 is None:
            return
        vis = cv2.resize(bgr_frame, (320, 240))
        h, w = vis.shape[:2]
        if norm_landmarks:
            pts: dict[int, tuple[int, int]] = {}
            for idx in (0, 7, 8, 11, 12, 13, 14, 15, 16):
                if idx < len(norm_landmarks):
                    lm = norm_landmarks[idx]
                    pts[idx] = (int(np.clip(lm.x, 0.0, 1.0) * w), int(np.clip(lm.y, 0.0, 1.0) * h))
            for a, b in POSE_CONNECTIONS:
                if a in pts and b in pts:
                    cv2.line(vis, pts[a], pts[b], (248, 189, 56), 2, cv2.LINE_AA)
            for px, py in pts.values():
                cv2.circle(vis, (px, py), 4, (56, 189, 248), -1, cv2.LINE_AA)

        # Mirror horizontally for natural selfie monitor display after geometry drawing
        vis = cv2.flip(vis, 1)
        label = f"WEBCAM · POSE {int(conf * 100)}%" if norm_landmarks else "WEBCAM · SEARCHING POSE"
        color = (110, 231, 183) if norm_landmarks else (147, 197, 253)
        cv2.rectangle(vis, (6, 6), (225, 28), (10, 14, 20), -1)
        cv2.putText(vis, label, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if ok:
            with self._lock:
                self._latest_preview_jpeg = bytes(buf)

    def _project_from_landmarks(
        self,
        norm_lms: list[Any],
        world_lms: list[Any] | None,
    ) -> tuple[dict[str, list[float]], dict[str, float], list[str], float]:
        from src.simulation.human_avatar import solve_two_link_arm_ik

        anchor = self.calibration.torso_anchor
        ls_n, rs_n = norm_lms[11], norm_lms[12]
        mid_x_n = 0.5 * (float(ls_n.x) + float(rs_n.x))
        mid_y_n = 0.5 * (float(ls_n.y) + float(rs_n.y))

        # Keep canonical biomechanical pelvis/torso/head structure so noisy webcam depth never
        # triggers OOD variance spikes on rigid bone lengths while still tracking sway/lean.
        sway_y = float(np.clip((0.5 - mid_x_n) * 0.14, -0.05, 0.05))
        lean_x = float(np.clip((0.55 - mid_y_n) * 0.16, -0.04, 0.06))
        pelvis = np.array([1.06 - lean_x * 0.5, sway_y * 0.5, 0.62], dtype=np.float64)
        torso = pelvis + np.array([-0.015 - lean_x * 0.5, sway_y * 0.5, 0.240], dtype=np.float64)
        head = torso + np.array([-0.010 - lean_x * 0.3, sway_y * 0.3, 0.210], dtype=np.float64)
        right_shoulder = torso + np.array([0.0, 0.200, 0.010], dtype=np.float64)
        left_shoulder = torso + np.array([0.0, -0.200, 0.010], dtype=np.float64)

        ref_lms = world_lms if world_lms and len(world_lms) >= 17 else norm_lms
        use_world = bool(world_lms and len(world_lms) >= 17)
        sh_mid = np.array(
            [
                0.5 * (float(ref_lms[11].x) + float(ref_lms[12].x)),
                0.5 * (float(ref_lms[11].y) + float(ref_lms[12].y)),
                0.5 * (float(ref_lms[11].z) + float(ref_lms[12].z)),
            ],
            dtype=np.float64,
        )

        def wrist_from_landmark(idx: int, side_sign: float) -> tuple[np.ndarray, float]:
            vis = float(getattr(norm_lms[idx], "visibility", 0.75))
            lm = ref_lms[idx]
            rest_pt = np.array([0.86, sway_y + side_sign * 0.20, 0.66], dtype=np.float64)
            if vis < 0.30:
                return rest_pt, vis
            if use_world:
                dx_w = float(lm.x) - sh_mid[0]
                dy_w = float(lm.y) - sh_mid[1]
                dz_w = float(lm.z) - sh_mid[2]
                # Map camera-forward extension or upward forearm lift cleanly into tabletop x ∈ [0.52, 0.88]
                forward_ext = 0.85 * max(0.0, -dz_w - 0.05) + 0.45 * max(0.0, 0.24 - dy_w)
                wx = float(np.clip(0.88 - forward_ext * self.calibration.reach_gain_x, 0.52, 0.90))
                wy = float(np.clip(sway_y - dx_w * self.calibration.reach_gain_y, -0.36, 0.38))
                wz = float(np.clip(0.64 - (dy_w - 0.14) * self.calibration.reach_gain_z, 0.54, 0.74))
            else:
                dx_n = float(lm.x) - mid_x_n
                dy_n = float(lm.y) - mid_y_n
                dz_n = float(lm.z) - 0.5 * (float(ls_n.z) + float(rs_n.z))
                forward_ext = max(0.0, -dz_n - 0.05)
                wx = float(np.clip(0.86 - forward_ext * 1.15, 0.52, 0.90))
                wy = float(np.clip(sway_y - dx_n * 1.35, -0.36, 0.38))
                wz = float(np.clip(0.64 + (0.18 - dy_n) * 0.45, 0.54, 0.74))
            return np.array([wx, wy, wz], dtype=np.float64), vis

        rw_raw, rw_vis = wrist_from_landmark(16, 1.0)
        lw_raw, lw_vis = wrist_from_landmark(15, -1.0)

        r_elbow, r_wrist = solve_two_link_arm_ik(right_shoulder, rw_raw, 0.30, 0.32, 1.0, elbow_flare=0.08)
        l_elbow, l_wrist = solve_two_link_arm_ik(left_shoulder, lw_raw, 0.30, 0.32, -1.0, elbow_flare=0.08)

        keypoints: dict[str, list[float]] = {
            "pelvis": [round(float(v), 4) for v in pelvis],
            "torso": [round(float(v), 4) for v in torso],
            "head": [round(float(v), 4) for v in head],
            "right_shoulder": [round(float(v), 4) for v in right_shoulder],
            "right_elbow": [round(float(v), 4) for v in r_elbow],
            "right_wrist": [round(float(v), 4) for v in r_wrist],
            "left_shoulder": [round(float(v), 4) for v in left_shoulder],
            "left_elbow": [round(float(v), 4) for v in l_elbow],
            "left_wrist": [round(float(v), 4) for v in l_wrist],
        }

        occluded: list[str] = []
        vis_vals: list[float] = [float(getattr(norm_lms[i], "visibility", 0.75)) for i in (0, 11, 12, 13, 14, 15, 16)]
        for name, vis in [("right_wrist", rw_vis), ("left_wrist", lw_vis)]:
            if vis < 0.30:
                occluded.append(name)

        # Estimate live yaw from user head turn; blend subtle gaze focus toward forward-reaching hand
        # around realistic workbench viewing elevation (-0.80 rad).
        yaw_offset = 0.0
        pitch_delta = 0.0
        if len(norm_lms) > 8:
            nose = norm_lms[0]
            l_ear = norm_lms[7]
            r_ear = norm_lms[8]
            ear_mid_x = 0.5 * (float(l_ear.x) + float(r_ear.x))
            ear_mid_y = 0.5 * (float(l_ear.y) + float(r_ear.y))
            ear_span = max(abs(float(l_ear.x) - float(r_ear.x)), 0.04)
            yaw_offset = float(np.clip((ear_mid_x - float(nose.x)) / ear_span * 0.55, -0.65, 0.65))
            pitch_delta = float(np.clip((ear_mid_y - float(nose.y)) * 0.45, -0.18, 0.18))

        reach_ratio = float(np.clip((0.84 - r_wrist[0]) / 0.24, 0.0, 1.0))
        if reach_ratio > 0.15:
            reach_yaw = float(np.arctan2(r_wrist[1] - torso[1], max(-(r_wrist[0] - torso[0]), 0.08)))
            yaw_offset = 0.4 * yaw_offset + 0.6 * float(np.clip(reach_yaw, -0.65, 0.65))

        pitch_rad = float(np.clip(self.calibration.table_gaze_pitch + pitch_delta, -1.05, -0.45))
        gaze_vec = np.array(
            [
                -np.cos(yaw_offset) * np.cos(pitch_rad),
                np.sin(yaw_offset) * np.cos(pitch_rad),
                np.sin(pitch_rad),
            ],
            dtype=np.float64,
        )
        gaze_vec /= max(float(np.linalg.norm(gaze_vec)), 1e-6)
        orientation = {
            "yaw_rad": round(float(np.pi - yaw_offset), 4),
            "pitch_rad": round(float(pitch_rad), 4),
            "gaze_x": round(float(gaze_vec[0]), 4),
            "gaze_y": round(float(gaze_vec[1]), 4),
            "gaze_z": round(float(gaze_vec[2]), 4),
        }

        mean_vis = float(np.mean(vis_vals)) if vis_vals else 0.5
        if not occluded and mean_vis >= 0.45:
            conf = 0.94 + 0.06 * float(np.clip((mean_vis - 0.45) / 0.50, 0.0, 1.0))
        else:
            conf = float(np.clip(mean_vis, 0.20, 0.92))
        return keypoints, orientation, occluded, round(conf, 4)

    def read_observation(self, timestamp: float) -> dict[str, Any] | None:
        if not self._active or self._cap is None or self._cv2 is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return self._fallback_observation(timestamp)

        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        norm_lms: list[Any] | None = None
        world_lms: list[Any] | None = None

        if self._pose_task is not None:
            now_ms = int(time.monotonic() * 1000)
            ts_ms = max(self._last_ts_ms + 1, now_ms)
            self._last_ts_ms = ts_ms
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._pose_task.detect_for_video(mp_img, ts_ms)
            if res.pose_landmarks:
                norm_lms = res.pose_landmarks[0]
                world_lms = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
        elif self._legacy_pose is not None:
            res = self._legacy_pose.process(rgb)
            if res.pose_landmarks:
                norm_lms = res.pose_landmarks.landmark
                world_lms = res.pose_world_landmarks.landmark if res.pose_world_landmarks else None

        if norm_lms:
            keypoints, orientation, occluded, conf = self._project_from_landmarks(norm_lms, world_lms)
            self._encode_preview(frame, norm_lms, conf)
            obs = {
                "timestamp": timestamp,
                "frame_index": self._frame_idx,
                "person_id": "human_webcam_01",
                "keypoints": keypoints,
                "hand_landmarks": {},
                "body_orientation": orientation,
                "tracking_confidence": round(conf, 4),
                "occluded_joints": occluded,
            }
            self._last_valid_obs = obs
            self._frame_idx += 1
            return obs

        self._encode_preview(frame, None, 0.25)
        return self._fallback_observation(timestamp)

    def _fallback_observation(self, timestamp: float) -> dict[str, Any]:
        prev_kps = (
            self._last_valid_obs["keypoints"]
            if self._last_valid_obs is not None
            else {k: list(v) for k, v in REST_KEYPOINTS.items()}
        )
        prev_ori = (
            self._last_valid_obs["body_orientation"]
            if self._last_valid_obs is not None
            else {"yaw_rad": 3.14, "pitch_rad": -0.18, "gaze_x": -0.98, "gaze_y": 0.0, "gaze_z": -0.18}
        )
        self._frame_idx += 1
        return {
            "timestamp": timestamp,
            "frame_index": self._frame_idx - 1,
            "person_id": "human_webcam_01",
            "keypoints": {k: list(v) for k, v in prev_kps.items()},
            "hand_landmarks": {},
            "body_orientation": dict(prev_ori),
            "tracking_confidence": 0.22,
            "occluded_joints": ["right_wrist", "left_wrist"],
        }
