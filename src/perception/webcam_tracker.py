"""Optional local-only webcam perception backend using OpenCV and MediaPipe Tasks.

Supports MediaPipe PoseLandmarker + HandLandmarker so a user can effortlessly aim
with either hand and close a FIST to lock onto a target object cleanly, relaxing
their arm while the 7-DOF Panda executes retrieval and handover.

Privacy guarantee: All frames are processed transiently in-memory; no video or
image buffers are persisted to disk or transmitted to external networks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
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
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_POSE_MODEL_PATH = PROJECT_ROOT / "models" / "perception" / "pose_landmarker_lite.task"
DEFAULT_HAND_MODEL_PATH = PROJECT_ROOT / "models" / "perception" / "hand_landmarker.task"

REST_KEYPOINTS: dict[str, list[float]] = {
    "pelvis": [1.06, 0.0, 0.62],
    "torso": [1.04, 0.0, 0.86],
    "head": [1.02, 0.0, 1.07],
    "right_shoulder": [1.04, 0.2, 0.87],
    "right_elbow": [0.94, 0.24, 0.72],
    "right_wrist": [0.86, 0.2, 0.66],
    "left_shoulder": [1.04, -0.2, 0.87],
    "left_elbow": [0.94, -0.24, 0.72],
    "left_wrist": [0.86, -0.2, 0.66],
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

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

# Optimal tabletop reach waypoints matching the trained SpatioTemporalTransformer envelope
LOCKED_APPROACH_POSE: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "red_component": (
        np.array([0.71, 0.144, 0.60], dtype=np.float64),
        np.array([0.34, 0.24, 0.45], dtype=np.float64),
    ),
    "blue_component": (
        np.array([0.71, 0.22, 0.60], dtype=np.float64),
        np.array([0.38, 0.32, 0.45], dtype=np.float64),
    ),
    "screwdriver": (
        np.array([0.70, -0.22, 0.60], dtype=np.float64),
        np.array([0.42, -0.24, 0.45], dtype=np.float64),
    ),
}


@dataclass
class CameraCalibration:
    """Maps MediaPipe metric/normalized camera coordinates into workstation coordinates."""

    torso_anchor: np.ndarray = field(default_factory=lambda: np.array([1.05, 0.0, 0.86], dtype=np.float64))
    reach_gain_x: float = 1.45
    reach_gain_y: float = 1.25
    reach_gain_z: float = 0.38
    table_gaze_pitch: float = -0.80


def classify_hand_gesture(hand_landmarks: list[Any]) -> str:
    """Classify a 21-landmark hand into 'fist', 'open_palm', or 'neutral'."""
    if len(hand_landmarks) < 21:
        return "neutral"

    wrist = hand_landmarks[0]
    mid_mcp = hand_landmarks[9]
    palm_len = max(
        math.hypot(float(mid_mcp.x) - float(wrist.x), float(mid_mcp.y) - float(wrist.y)),
        1e-4,
    )

    finger_pairs = ((8, 5), (12, 9), (16, 13), (20, 17))
    closed_count = 0
    open_count = 0
    for tip_idx, mcp_idx in finger_pairs:
        tip = hand_landmarks[tip_idx]
        mcp = hand_landmarks[mcp_idx]
        d_tip_wrist = math.hypot(float(tip.x) - float(wrist.x), float(tip.y) - float(wrist.y))
        d_mcp_wrist = max(
            math.hypot(float(mcp.x) - float(wrist.x), float(mcp.y) - float(wrist.y)),
            1e-4,
        )
        d_tip_mcp = math.hypot(float(tip.x) - float(mcp.x), float(tip.y) - float(mcp.y))

        ratio = d_tip_wrist / d_mcp_wrist
        if ratio <= 1.18 or d_tip_mcp <= 0.56 * palm_len:
            closed_count += 1
        elif ratio >= 1.45 and d_tip_mcp >= 0.65 * palm_len:
            open_count += 1

    if closed_count >= 3:
        return "fist"
    if open_count >= 3:
        return "open_palm"
    return "neutral"


class WebcamPerceptionSource:
    """Optional real-time local webcam pose & fist-lock tracker (MediaPipe Tasks + OpenCV)."""

    def __init__(
        self,
        camera_index: int = 0,
        calibration: CameraCalibration | None = None,
        pose_model_path: Path | None = None,
        hand_model_path: Path | None = None,
    ) -> None:
        self.camera_index = camera_index
        self.calibration = calibration or CameraCalibration()
        self.pose_model_path = pose_model_path or DEFAULT_POSE_MODEL_PATH
        self.hand_model_path = hand_model_path or DEFAULT_HAND_MODEL_PATH
        self._cap: Any = None
        self._pose_task: Any = None
        self._hand_task: Any = None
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

        # Gesture-lock state for effortless one-shot object selection
        self.locked_target: str | None = None
        self._aim_target: str = "red_component"
        self._fist_streak = 0
        self._open_streak = 0
        self._rearm_ready = True
        self._lock_progress = 0.0
        self._lock_ticks = 0
        self._current_gesture = "none"

    def _ensure_model(self, path: Path, url: str) -> Path | None:
        if path.exists() and path.stat().st_size > 100_000:
            return path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, path)
            if path.exists() and path.stat().st_size > 100_000:
                return path
        except Exception as exc:
            logger.warning(
                "Could not fetch MediaPipe model bundle",
                extra={"extra_fields": {"path": str(path), "error": str(exc)}},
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

    def reset_lock(self) -> None:
        self.locked_target = None
        self._fist_streak = 0
        self._open_streak = 0
        self._rearm_ready = True
        self._lock_progress = 0.0
        self._lock_ticks = 0

    def start(self) -> bool:
        self.stop()
        self.last_error = None
        self.reset_lock()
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
        pose_path = self._ensure_model(self.pose_model_path, POSE_TASK_URL)
        if pose_path is not None and hasattr(self._mp, "tasks"):
            try:
                from mediapipe.tasks.python import BaseOptions, vision

                pose_opts = vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(pose_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.45,
                    min_pose_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self._pose_task = vision.PoseLandmarker.create_from_options(pose_opts)
                model_loaded = True

                hand_path = self._ensure_model(self.hand_model_path, HAND_TASK_URL)
                if hand_path is not None:
                    hand_opts = vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(hand_path)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_hands=2,
                        min_hand_detection_confidence=0.45,
                        min_hand_presence_confidence=0.45,
                        min_tracking_confidence=0.45,
                    )
                    self._hand_task = vision.HandLandmarker.create_from_options(hand_opts)
            except Exception as exc:
                logger.warning("MediaPipe Tasks init failed", extra={"extra_fields": {"error": str(exc)}})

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
        logger.info("Local webcam perception started with fist-lock support (zero retention mode)")
        return True

    def stop(self) -> None:
        self._active = False
        self.reset_lock()
        with self._lock:
            self._latest_preview_jpeg = None
        if self._pose_task is not None:
            try:
                self._pose_task.close()
            except Exception:
                pass
            self._pose_task = None
        if self._hand_task is not None:
            try:
                self._hand_task.close()
            except Exception:
                pass
            self._hand_task = None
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

    def _select_aim_target(self, img_x: float, available_targets: set[str] | None = None) -> str:
        """Map horizontal camera position [0..1] cleanly to an assistable workstation object."""
        # Un-mirrored camera image: smaller x = user's RIGHT side; larger x = user's LEFT side
        if img_x < 0.35:
            preferred = ["blue_component", "red_component", "screwdriver"]
        elif img_x < 0.56:
            preferred = ["red_component", "blue_component", "screwdriver"]
        else:
            preferred = ["screwdriver", "red_component", "blue_component"]
        if available_targets:
            for cand in preferred:
                if cand in available_targets:
                    return cand
        return preferred[0]

    def _update_fist_lock_state(
        self,
        hand_landmarks_list: list[list[Any]],
        norm_pose: list[Any] | None,
        available_targets: set[str] | None = None,
    ) -> tuple[str, str, float]:
        """Update live aiming target & fist-lock latch from HandLandmarker frames."""
        active_hand: list[Any] | None = None
        if hand_landmarks_list:
            # Prefer whichever detected hand sits higher in the image (smaller y = actively raised)
            active_hand = min(hand_landmarks_list, key=lambda h: float(h[0].y))
            hand_cx = 0.5 * (float(active_hand[0].x) + float(active_hand[9].x))
            gesture = classify_hand_gesture(active_hand)
        else:
            gesture = "none"
            hand_cx = 0.45
            if norm_pose and len(norm_pose) >= 17:
                # Fall back to whichever wrist is raised higher cleanly
                rw = norm_pose[16]
                lw = norm_pose[15]
                rw_vis = float(getattr(rw, "visibility", 0.0))
                lw_vis = float(getattr(lw, "visibility", 0.0))
                if rw_vis >= 0.35 and (lw_vis < 0.35 or float(rw.y) <= float(lw.y)):
                    hand_cx = float(rw.x)
                elif lw_vis >= 0.35:
                    hand_cx = float(lw.x)

        self._current_gesture = gesture

        if self.locked_target is not None and available_targets is not None and self.locked_target not in available_targets:
            # Target already picked up or waiting in handover zone; wait cleanly until completion
            pass

        if gesture != "fist":
            self._fist_streak = 0
            if not self._rearm_ready:
                self._rearm_ready = True

        if gesture == "open_palm":
            self._open_streak += 1
            if self.locked_target is not None and self._open_streak >= 4:
                self.locked_target = None
                self._lock_progress = 0.0
                self._lock_ticks = 0
                self._open_streak = 0
        else:
            self._open_streak = 0

        if active_hand is not None and (self.locked_target is None or gesture != "fist"):
            self._aim_target = self._select_aim_target(hand_cx, available_targets=available_targets)

        if gesture == "fist" and self._rearm_ready:
            self._fist_streak += 1
            if self._fist_streak >= 2:
                aimed = self._select_aim_target(hand_cx, available_targets=available_targets)
                self.locked_target = aimed
                self._aim_target = aimed
                self._rearm_ready = False
                self._fist_streak = 0
                self._lock_ticks = 0
                self._lock_progress = 0.0
                logger.info(
                    "Fist gesture locked onto workstation target",
                    extra={"extra_fields": {"locked_target": aimed}},
                )
        elif self.locked_target is not None:
            self._lock_ticks += 1
            self._lock_progress = min(1.0, self._lock_ticks / 24.0)

        if self.locked_target is None:
            self._lock_ticks = 0
            self._lock_progress = 0.0

        return gesture, self._aim_target, hand_cx

    def _encode_preview(
        self,
        bgr_frame: np.ndarray,
        norm_pose: list[Any] | None,
        hand_landmarks_list: list[list[Any]],
        conf: float,
    ) -> None:
        cv2 = self._cv2
        if cv2 is None:
            return
        vis = cv2.resize(bgr_frame, (320, 240))
        h, w = vis.shape[:2]

        if norm_pose:
            pts: dict[int, tuple[int, int]] = {}
            for idx in (0, 7, 8, 11, 12, 13, 14, 15, 16):
                if idx < len(norm_pose):
                    lm = norm_pose[idx]
                    pts[idx] = (int(np.clip(lm.x, 0.0, 1.0) * w), int(np.clip(lm.y, 0.0, 1.0) * h))
            for a, b in POSE_CONNECTIONS:
                if a in pts and b in pts:
                    cv2.line(vis, pts[a], pts[b], (248, 189, 56), 2, cv2.LINE_AA)
            for px, py in pts.values():
                cv2.circle(vis, (px, py), 3, (56, 189, 248), -1, cv2.LINE_AA)

        # Draw 21-point hand skeletons in emerald (locked/fist) or sky (aiming)
        for hand_lms in hand_landmarks_list:
            hpts = [
                (int(np.clip(lm.x, 0.0, 1.0) * w), int(np.clip(lm.y, 0.0, 1.0) * h))
                for lm in hand_lms
            ]
            line_col = (110, 231, 183) if (self._current_gesture == "fist" or self.locked_target) else (248, 189, 56)
            for a, b in HAND_CONNECTIONS:
                if a < len(hpts) and b < len(hpts):
                    cv2.line(vis, hpts[a], hpts[b], line_col, 2, cv2.LINE_AA)
            for px, py in hpts:
                cv2.circle(vis, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)

        # Mirror horizontally for natural selfie preview
        vis = cv2.flip(vis, 1)
        if self.locked_target:
            label = f"LOCKED: {self.locked_target.upper()} (RELAX ARM)"
            color = (110, 231, 183)
        elif hand_landmarks_list:
            g_tag = "FIST" if self._current_gesture == "fist" else "AIM"
            label = f"{g_tag}: {self._aim_target.upper()} | CLOSE FIST"
            color = (56, 189, 248)
        elif norm_pose:
            label = f"POSE {int(conf * 100)}% · RAISE HAND TO AIM"
            color = (147, 197, 253)
        else:
            label = "WEBCAM · STEP INTO FRAME"
            color = (148, 163, 184)

        cv2.rectangle(vis, (4, 4), (316, 26), (10, 14, 20), -1)
        cv2.putText(vis, label[:36], (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color, 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            with self._lock:
                self._latest_preview_jpeg = bytes(buf)

    def _locked_wrist_waypoint(self, rest_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute phase-aware right wrist waypoint and gaze target for fist-locked approach."""
        from src.simulation.human_avatar import minimum_jerk_blend

        assert self.locked_target in LOCKED_APPROACH_POSE
        rw_goal, gaze_obj = LOCKED_APPROACH_POSE[self.locked_target]
        blend = minimum_jerk_blend(self._lock_progress)
        rw_raw = rest_r + blend * (rw_goal - rest_r)
        # Slowly ease outward after initial grasp window so the robot arm retains generous ISO/TS 15066 clearance
        if self._lock_ticks > 36:
            yield_u = minimum_jerk_blend(min(1.0, (self._lock_ticks - 36) / 30.0))
            rw_standoff = np.array([0.80, float(rw_goal[1]) * 0.85, 0.64], dtype=np.float64)
            rw_raw = rw_goal + yield_u * (rw_standoff - rw_goal)
        return rw_raw, gaze_obj

    def _build_locked_pose_and_orientation(
        self,
        pelvis: np.ndarray,
        torso: np.ndarray,
        head: np.ndarray,
        right_shoulder: np.ndarray,
        left_shoulder: np.ndarray,
        rest_r: np.ndarray,
        rest_l: np.ndarray,
    ) -> tuple[dict[str, list[float]], dict[str, float]]:
        """Build causal locked-target upper-body keypoints and gaze vector for the locked object."""
        from src.simulation.human_avatar import solve_two_link_arm_ik

        rw_raw, gaze_obj = self._locked_wrist_waypoint(rest_r)
        r_elbow, r_wrist = solve_two_link_arm_ik(right_shoulder, rw_raw, 0.30, 0.32, 1.0, elbow_flare=0.08)
        l_elbow, l_wrist = solve_two_link_arm_ik(left_shoulder, rest_l, 0.30, 0.32, -1.0, elbow_flare=0.08)

        gaze_vec = gaze_obj - head
        gaze_vec /= max(float(np.linalg.norm(gaze_vec)), 1e-6)
        keypoints = {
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
        orientation = {
            "yaw_rad": round(float(np.arctan2(gaze_vec[1], gaze_vec[0])), 4),
            "pitch_rad": round(float(np.arcsin(np.clip(gaze_vec[2], -1.0, 1.0))), 4),
            "gaze_x": round(float(gaze_vec[0]), 4),
            "gaze_y": round(float(gaze_vec[1]), 4),
            "gaze_z": round(float(gaze_vec[2]), 4),
        }
        return keypoints, orientation

    def _project_from_landmarks(
        self,
        norm_lms: list[Any],
        world_lms: list[Any] | None,
        active_hand_lms: list[Any] | None = None,
    ) -> tuple[dict[str, list[float]], dict[str, float], list[str], float]:
        from src.simulation.human_avatar import solve_two_link_arm_ik

        ls_n, rs_n = norm_lms[11], norm_lms[12]
        mid_x_n = 0.5 * (float(ls_n.x) + float(rs_n.x))
        mid_y_n = 0.5 * (float(ls_n.y) + float(rs_n.y))

        sway_y = float(np.clip((0.5 - mid_x_n) * 0.14, -0.05, 0.05))
        lean_x = float(np.clip((0.55 - mid_y_n) * 0.16, -0.04, 0.06))
        pelvis = np.array([1.06 - lean_x * 0.5, sway_y * 0.5, 0.62], dtype=np.float64)
        torso = pelvis + np.array([-0.015 - lean_x * 0.5, sway_y * 0.5, 0.240], dtype=np.float64)
        head = torso + np.array([-0.010 - lean_x * 0.3, sway_y * 0.3, 0.210], dtype=np.float64)
        right_shoulder = torso + np.array([0.0, 0.200, 0.010], dtype=np.float64)
        left_shoulder = torso + np.array([0.0, -0.200, 0.010], dtype=np.float64)

        rest_r = np.array([0.86, sway_y + 0.20, 0.66], dtype=np.float64)
        rest_l = np.array([0.86, sway_y - 0.20, 0.66], dtype=np.float64)

        if self.locked_target in LOCKED_APPROACH_POSE:
            keypoints, orientation = self._build_locked_pose_and_orientation(
                pelvis,
                torso,
                head,
                right_shoulder,
                left_shoulder,
                rest_r,
                rest_l,
            )
            return keypoints, orientation, [], 0.99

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
            rest_pt = rest_r if side_sign > 0 else rest_l
            if vis < 0.30:
                return rest_pt, vis
            if use_world:
                dx_w = float(lm.x) - sh_mid[0]
                dy_w = float(lm.y) - sh_mid[1]
                dz_w = float(lm.z) - sh_mid[2]
                forward_ext = 0.85 * max(0.0, -dz_w - 0.05) + 0.45 * max(0.0, 0.24 - dy_w)
                wx = float(np.clip(0.88 - forward_ext * self.calibration.reach_gain_x, 0.54, 0.90))
                wy = float(np.clip(sway_y - dx_w * self.calibration.reach_gain_y, -0.36, 0.38))
                wz = float(np.clip(0.64 - (dy_w - 0.14) * self.calibration.reach_gain_z, 0.54, 0.74))
            else:
                dx_n = float(lm.x) - mid_x_n
                dy_n = float(lm.y) - mid_y_n
                dz_n = float(lm.z) - 0.5 * (float(ls_n.z) + float(rs_n.z))
                forward_ext = max(0.0, -dz_n - 0.05)
                wx = float(np.clip(0.88 - forward_ext * 1.15, 0.54, 0.90))
                wy = float(np.clip(sway_y - dx_n * 1.35, -0.36, 0.38))
                wz = float(np.clip(0.64 + (0.18 - dy_n) * 0.45, 0.54, 0.74))
            return np.array([wx, wy, wz], dtype=np.float64), vis

        rw_raw, rw_vis = wrist_from_landmark(16, 1.0)
        lw_raw, lw_vis = wrist_from_landmark(15, -1.0)

        # If HandLandmarker sees an actively raised hand (either side), steer aiming smoothly
        if active_hand_lms is not None:
            hx = 0.5 * (float(active_hand_lms[0].x) + float(active_hand_lms[9].x))
            hy = 0.5 * (float(active_hand_lms[0].y) + float(active_hand_lms[9].y))
            aim_wy = float(np.clip((0.5 - hx) * 1.35, -0.34, 0.36))
            aim_wx = float(np.clip(0.76 - max(0.0, 0.72 - hy) * 0.25, 0.62, 0.80))
            if rw_raw[0] >= lw_raw[0]:
                rw_raw = np.array([aim_wx, aim_wy, 0.62], dtype=np.float64)
                rw_vis = max(rw_vis, 0.92)

        r_elbow, r_wrist = solve_two_link_arm_ik(right_shoulder, rw_raw, 0.30, 0.32, 1.0, elbow_flare=0.08)
        l_elbow, l_wrist = solve_two_link_arm_ik(left_shoulder, lw_raw, 0.30, 0.32, -1.0, elbow_flare=0.08)

        keypoints = {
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

    def _locked_observation_without_pose(self, timestamp: float) -> dict[str, Any]:
        """Continue emitting causal locked-target pose even after user drops arm to rest."""
        pelvis = np.array(REST_KEYPOINTS["pelvis"], dtype=np.float64)
        torso = np.array(REST_KEYPOINTS["torso"], dtype=np.float64)
        head = np.array(REST_KEYPOINTS["head"], dtype=np.float64)
        right_shoulder = np.array(REST_KEYPOINTS["right_shoulder"], dtype=np.float64)
        left_shoulder = np.array(REST_KEYPOINTS["left_shoulder"], dtype=np.float64)
        rest_r = np.array(REST_KEYPOINTS["right_wrist"], dtype=np.float64)
        rest_l = np.array(REST_KEYPOINTS["left_wrist"], dtype=np.float64)

        keypoints, orientation = self._build_locked_pose_and_orientation(
            pelvis,
            torso,
            head,
            right_shoulder,
            left_shoulder,
            rest_r,
            rest_l,
        )
        self._frame_idx += 1
        return {
            "timestamp": timestamp,
            "frame_index": self._frame_idx - 1,
            "person_id": "human_webcam_01",
            "keypoints": keypoints,
            "hand_landmarks": {},
            "body_orientation": orientation,
            "tracking_confidence": 0.99,
            "occluded_joints": [],
            "gesture": self._current_gesture,
            "aim_target": self._aim_target,
            "locked_target": self.locked_target,
        }

    def read_observation(
        self,
        timestamp: float,
        available_targets: set[str] | None = None,
    ) -> dict[str, Any] | None:
        if not self._active or self._cap is None or self._cv2 is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return self._fallback_observation(timestamp)

        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        norm_pose: list[Any] | None = None
        world_pose: list[Any] | None = None
        hand_lms_list: list[list[Any]] = []

        if self._pose_task is not None:
            now_ms = int(time.monotonic() * 1000)
            ts_ms = max(self._last_ts_ms + 1, now_ms)
            self._last_ts_ms = ts_ms
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            pres = self._pose_task.detect_for_video(mp_img, ts_ms)
            if pres.pose_landmarks:
                norm_pose = pres.pose_landmarks[0]
                world_pose = pres.pose_world_landmarks[0] if pres.pose_world_landmarks else None
            if self._hand_task is not None:
                hres = self._hand_task.detect_for_video(mp_img, ts_ms)
                if hres.hand_landmarks:
                    hand_lms_list = list(hres.hand_landmarks)
        elif self._legacy_pose is not None:
            res = self._legacy_pose.process(rgb)
            if res.pose_landmarks:
                norm_pose = res.pose_landmarks.landmark
                world_pose = res.pose_world_landmarks.landmark if res.pose_world_landmarks else None

        gesture, aim_target, _ = self._update_fist_lock_state(
            hand_lms_list,
            norm_pose,
            available_targets=available_targets,
        )
        active_hand = min(hand_lms_list, key=lambda h: float(h[0].y)) if hand_lms_list else None

        if norm_pose:
            keypoints, orientation, occluded, conf = self._project_from_landmarks(
                norm_pose,
                world_pose,
                active_hand_lms=active_hand,
            )
            self._encode_preview(frame, norm_pose, hand_lms_list, conf)
            obs = {
                "timestamp": timestamp,
                "frame_index": self._frame_idx,
                "person_id": "human_webcam_01",
                "keypoints": keypoints,
                "hand_landmarks": {},
                "body_orientation": orientation,
                "tracking_confidence": round(conf, 4),
                "occluded_joints": occluded,
                "gesture": gesture,
                "aim_target": aim_target,
                "locked_target": self.locked_target,
            }
            self._last_valid_obs = obs
            self._frame_idx += 1
            return obs

        if self.locked_target in LOCKED_APPROACH_POSE:
            self._encode_preview(frame, None, hand_lms_list, 0.99)
            obs = self._locked_observation_without_pose(timestamp)
            self._last_valid_obs = obs
            return obs

        self._encode_preview(frame, None, hand_lms_list, 0.25)
        return self._fallback_observation(timestamp)

    def _fallback_observation(self, timestamp: float) -> dict[str, Any]:
        if self.locked_target in LOCKED_APPROACH_POSE:
            return self._locked_observation_without_pose(timestamp)
        prev_kps = (
            self._last_valid_obs["keypoints"]
            if self._last_valid_obs is not None
            else {k: list(v) for k, v in REST_KEYPOINTS.items()}
        )
        prev_ori = (
            self._last_valid_obs["body_orientation"]
            if self._last_valid_obs is not None
            else {"yaw_rad": 3.14, "pitch_rad": -0.78, "gaze_x": -0.71, "gaze_y": 0.0, "gaze_z": -0.70}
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
            "gesture": self._current_gesture,
            "aim_target": self._aim_target,
            "locked_target": self.locked_target,
        }
