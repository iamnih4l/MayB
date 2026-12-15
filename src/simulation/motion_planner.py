"""7-DOF RRT-Connect collision-free joint-space motion planner and trajectory time-parameterizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.safety.supervisor import PANDA_Q_MAX, PANDA_Q_MIN
from src.simulation.human_avatar import minimum_jerk_blend
from src.simulation.kinematics import PandaKinematics


@dataclass
class PlannedTrajectory:
    waypoints: np.ndarray  # (T, 7)
    dt: float
    success: bool
    planner_name: str
    iterations: int
    raw_nodes: int


class RRTConnectPlanner:
    """Bidirectional RRT-Connect planner in 7-DOF Franka Panda configuration space."""

    def __init__(
        self,
        kinematics: PandaKinematics,
        step_size: float = 0.18,
        edge_check_res: float = 0.08,
        max_iterations: int = 350,
        seed: int = 42,
    ) -> None:
        self.kin = kinematics
        self.step_size = step_size
        self.edge_check_res = edge_check_res
        self.max_iterations = max_iterations
        self.rng = np.random.default_rng(seed)

    def _edge_free(
        self,
        q_a: np.ndarray,
        q_b: np.ndarray,
        mocap_pos: np.ndarray | None,
    ) -> bool:
        dist = float(np.linalg.norm(q_b - q_a))
        steps = max(2, int(np.ceil(dist / self.edge_check_res)))
        for s in range(1, steps + 1):
            q_interp = q_a + (s / steps) * (q_b - q_a)
            if not self.kin.is_state_collision_free(q_interp, mocap_pos=mocap_pos):
                return False
        return True

    def _nearest_idx(self, tree: list[np.ndarray], q: np.ndarray) -> int:
        arr = np.stack(tree, axis=0)
        dists = np.linalg.norm(arr - q[None, :], axis=-1)
        return int(np.argmin(dists))

    def _extend(
        self,
        tree: list[np.ndarray],
        parents: list[int],
        q_target: np.ndarray,
        mocap_pos: np.ndarray | None,
    ) -> tuple[str, int]:
        idx = self._nearest_idx(tree, q_target)
        q_near = tree[idx]
        diff = q_target - q_near
        dist = float(np.linalg.norm(diff))
        if dist < 1e-6:
            return "reached", idx

        if dist <= self.step_size:
            q_new = q_target.copy()
            status = "reached"
        else:
            q_new = q_near + (self.step_size / dist) * diff
            status = "advanced"

        if not self._edge_free(q_near, q_new, mocap_pos):
            return "trapped", idx

        tree.append(q_new)
        parents.append(idx)
        return status, len(tree) - 1

    def _shortcut_path(self, path: list[np.ndarray], mocap_pos: np.ndarray | None, trials: int = 24) -> list[np.ndarray]:
        if len(path) <= 2:
            return path
        smoothed = list(path)
        for _ in range(trials):
            if len(smoothed) <= 2:
                break
            i = int(self.rng.integers(0, len(smoothed) - 2))
            j = int(self.rng.integers(i + 2, len(smoothed)))
            if self._edge_free(smoothed[i], smoothed[j], mocap_pos):
                smoothed = smoothed[: i + 1] + smoothed[j:]
        return smoothed

    def _resample_minimum_jerk(
        self,
        path: list[np.ndarray],
        dt: float = 0.05,
        max_joint_speed: float = 1.05,
    ) -> np.ndarray:
        if len(path) == 1:
            return np.asarray(path, dtype=np.float64)

        pts = np.stack(path, axis=0)
        seg_dists = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        seg_inf = np.max(np.abs(np.diff(pts, axis=0)), axis=-1)
        total_len = float(np.sum(seg_dists))
        total_inf = float(np.sum(seg_inf))
        if total_len < 1e-4:
            return pts[-1:, :]

        duration = max(0.55, total_len / max_joint_speed, (total_inf * 1.88) / max_joint_speed)
        n_steps = max(8, int(np.ceil(duration / dt)))
        cum_len = np.concatenate([[0.0], np.cumsum(seg_dists)]) / total_len

        traj = []
        for k in range(1, n_steps + 1):
            u = minimum_jerk_blend(k / n_steps)
            seg_i = int(np.searchsorted(cum_len, u, side="right") - 1)
            seg_i = min(max(seg_i, 0), len(pts) - 2)
            span = max(cum_len[seg_i + 1] - cum_len[seg_i], 1e-6)
            alpha = float(np.clip((u - cum_len[seg_i]) / span, 0.0, 1.0))
            traj.append((1.0 - alpha) * pts[seg_i] + alpha * pts[seg_i + 1])
        return np.asarray(traj, dtype=np.float64)

    def plan_joint_trajectory(
        self,
        q_start: Sequence[float],
        q_goal: Sequence[float],
        mocap_pos: np.ndarray | None = None,
        dt: float = 0.05,
        max_joint_speed: float = 1.15,
    ) -> PlannedTrajectory:
        q0 = np.clip(np.asarray(q_start, dtype=np.float64), PANDA_Q_MIN, PANDA_Q_MAX)
        qg = np.clip(np.asarray(q_goal, dtype=np.float64), PANDA_Q_MIN, PANDA_Q_MAX)

        if not self.kin.is_state_collision_free(qg, mocap_pos=mocap_pos):
            return PlannedTrajectory(
                waypoints=q0[None, :],
                dt=dt,
                success=False,
                planner_name="rrt_connect",
                iterations=0,
                raw_nodes=1,
            )

        # Fast-path direct collision-free interpolation when valid
        if self._edge_free(q0, qg, mocap_pos):
            traj = self._resample_minimum_jerk([q0, qg], dt=dt, max_joint_speed=max_joint_speed)
            return PlannedTrajectory(
                waypoints=traj,
                dt=dt,
                success=True,
                planner_name="rrt_connect_direct",
                iterations=1,
                raw_nodes=2,
            )

        tree_a: list[np.ndarray] = [q0]
        parents_a: list[int] = [-1]
        tree_b: list[np.ndarray] = [qg]
        parents_b: list[int] = [-1]
        swapped = False

        for it in range(1, self.max_iterations + 1):
            if self.rng.random() < 0.25:
                q_rand = tree_b[0].copy()
            else:
                q_rand = self.rng.uniform(PANDA_Q_MIN, PANDA_Q_MAX)

            status_a, idx_a = self._extend(tree_a, parents_a, q_rand, mocap_pos)
            if status_a != "trapped":
                q_new = tree_a[idx_a]
                status_b = "advanced"
                idx_b = -1
                while status_b == "advanced":
                    status_b, idx_b = self._extend(tree_b, parents_b, q_new, mocap_pos)
                if status_b == "reached":
                    path_a = []
                    cur = idx_a
                    while cur != -1:
                        path_a.append(tree_a[cur])
                        cur = parents_a[cur]
                    path_a.reverse()

                    path_b = []
                    cur = idx_b
                    while cur != -1:
                        path_b.append(tree_b[cur])
                        cur = parents_b[cur]

                    full_path = path_a + path_b[1:]
                    if swapped:
                        full_path.reverse()
                    smoothed = self._shortcut_path(full_path, mocap_pos)
                    traj = self._resample_minimum_jerk(smoothed, dt=dt, max_joint_speed=max_joint_speed)
                    return PlannedTrajectory(
                        waypoints=traj,
                        dt=dt,
                        success=True,
                        planner_name="rrt_connect",
                        iterations=it,
                        raw_nodes=len(tree_a) + len(tree_b),
                    )

            tree_a, tree_b = tree_b, tree_a
            parents_a, parents_b = parents_b, parents_a
            swapped = not swapped

        return PlannedTrajectory(
            waypoints=q0[None, :],
            dt=dt,
            success=False,
            planner_name="rrt_connect",
            iterations=self.max_iterations,
            raw_nodes=len(tree_a) + len(tree_b),
        )
