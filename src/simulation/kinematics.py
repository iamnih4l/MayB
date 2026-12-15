"""7-DOF Franka Emika Panda Forward Kinematics, DLS Inverse Kinematics, and Collision Checking."""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np

from src.safety.supervisor import PANDA_Q_MAX, PANDA_Q_MIN

ARM_DOF = 7
PANDA_HOME_QPOS = np.array([0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785], dtype=np.float64)


class PandaKinematics:
    """Computes exact MuJoCo FK, analytic/geometric Jacobians, DLS IK, and collision checks."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.tcp_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
        self.arm_joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)
        ]
        self.arm_qpos_idx = np.array([int(model.jnt_qposadr[j]) for j in self.arm_joint_ids], dtype=int)
        self.arm_dof_idx = np.array([int(model.jnt_dofadr[j]) for j in self.arm_joint_ids], dtype=int)

        self.link_body_ids = {
            f"link{i}": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"link{i}") for i in range(1, 8)
        }
        self.link_body_ids["hand"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

        # Identify robot geoms vs environment/table/human geoms for collision checks
        self.robot_body_ids = set(self.link_body_ids.values()) | {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger"),
        }
        self.table_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "workstation_table")
        self.human_body_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in (
                "human_pelvis",
                "human_torso",
                "human_head",
                "human_r_upper_arm",
                "human_r_forearm",
                "human_r_hand",
                "human_l_upper_arm",
                "human_l_forearm",
                "human_l_hand",
            )
        }

    def _set_arm_qpos(self, qpos: Sequence[float], gripper_finger: float = 0.04) -> None:
        self.data.qpos[self.arm_qpos_idx] = np.asarray(qpos, dtype=np.float64)
        f1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")
        f2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")
        if f1 >= 0:
            self.data.qpos[self.model.jnt_qposadr[f1]] = gripper_finger
        if f2 >= 0:
            self.data.qpos[self.model.jnt_qposadr[f2]] = gripper_finger

    def forward_kinematics(self, qpos: Sequence[float]) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
        """Return (ee_pos [3], ee_rot_mat [3,3], link_positions)."""
        self._set_arm_qpos(qpos)
        mujoco.mj_kinematics(self.model, self.data)
        ee_pos = self.data.site_xpos[self.tcp_site_id].copy()
        ee_mat = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        links = {
            name: [round(float(x), 4) for x in self.data.xpos[bid]]
            for name, bid in self.link_body_ids.items()
            if bid >= 0
        }
        return ee_pos, ee_mat, links

    def compute_jacobian(self, qpos: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._set_arm_qpos(qpos)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tcp_site_id)
        j_pos = jacp[:, self.arm_dof_idx]
        j_rot = jacr[:, self.arm_dof_idx]
        ee_pos = self.data.site_xpos[self.tcp_site_id].copy()
        ee_mat = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        return np.vstack([j_pos, j_rot]), ee_pos, ee_mat

    def inverse_kinematics(
        self,
        target_pos: Sequence[float],
        q_init: Sequence[float] | None = None,
        target_z_down: bool = True,
        max_iters: int = 120,
        pos_tol: float = 0.004,
    ) -> tuple[np.ndarray, bool, float]:
        """Damped Least Squares 7-DOF IK with downward gripper alignment and nullspace regularization."""
        q = np.array(q_init if q_init is not None else PANDA_HOME_QPOS, dtype=np.float64)
        p_des = np.asarray(target_pos, dtype=np.float64)
        desired_z_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        damping = 0.06
        best_q = q.copy()
        best_err = float("inf")

        for _ in range(max_iters):
            jac, ee_pos, ee_mat = self.compute_jacobian(q)
            err_pos = p_des - ee_pos
            pos_err_norm = float(np.linalg.norm(err_pos))
            if pos_err_norm < best_err:
                best_err = pos_err_norm
                best_q = q.copy()

            if target_z_down:
                curr_z = ee_mat[:, 2]
                err_rot = np.cross(curr_z, desired_z_axis)
                err_6d = np.concatenate([err_pos, 0.45 * err_rot])
                j_use = jac
            else:
                err_6d = err_pos
                j_use = jac[:3]

            rot_err_norm = float(np.linalg.norm(err_6d[3:])) if target_z_down else 0.0
            if pos_err_norm < pos_tol and rot_err_norm < 0.08:
                return q, True, pos_err_norm

            # DLS: dq = J^T (J J^T + lambda^2 I)^-1 e + (I - J^+ J) k_null (q_home - q)
            jjt = j_use @ j_use.T + (damping**2) * np.eye(j_use.shape[0])
            j_pinv = j_use.T @ np.linalg.inv(jjt)
            dq_task = j_pinv @ err_6d
            null_proj = np.eye(ARM_DOF) - j_pinv @ j_use
            dq_null = null_proj @ (0.15 * (PANDA_HOME_QPOS - q))
            dq = np.clip(dq_task + dq_null, -0.25, 0.25)
            q = np.clip(q + dq, PANDA_Q_MIN, PANDA_Q_MAX)

        return best_q, best_err < 0.015, best_err

    def is_state_collision_free(
        self,
        qpos: Sequence[float],
        mocap_pos: np.ndarray | None = None,
        table_z: float = 0.42,
        min_human_sep: float = 0.22,
        min_ee_clearance: float = 0.025,
    ) -> bool:
        """Check joint limits, table clearance, MuJoCo contacts, and human separation."""
        q = np.asarray(qpos, dtype=np.float64)
        if np.any(q < PANDA_Q_MIN) or np.any(q > PANDA_Q_MAX):
            return False

        self._set_arm_qpos(q)
        if mocap_pos is not None and self.model.nmocap > 0:
            self.data.mocap_pos[:] = mocap_pos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

        ee_pos = self.data.site_xpos[self.tcp_site_id]
        if ee_pos[2] < table_z + min_ee_clearance:
            return False

        # Check all robot links stay above table and clear of human bodies
        robot_pts = [ee_pos]
        for name, bid in self.link_body_ids.items():
            if bid >= 0:
                p = self.data.xpos[bid]
                if name not in {"link1", "link2"} and p[2] < table_z + 0.025:
                    return False
                robot_pts.append(p)

        for c_i in range(self.data.ncon):
            con = self.data.contact[c_i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if (b1 in self.robot_body_ids and b2 == self.table_body_id) or (
                b2 in self.robot_body_ids and b1 == self.table_body_id
            ):
                if con.dist < -0.004:
                    return False
            if (b1 in self.robot_body_ids and b2 in self.human_body_ids) or (
                b2 in self.robot_body_ids and b1 in self.human_body_ids
            ):
                if con.dist < 0.04:
                    return False

        if mocap_pos is not None and len(mocap_pos) > 0:
            r_arr = np.stack(robot_pts, axis=0)
            dists = np.linalg.norm(r_arr[:, None, :] - mocap_pos[None, :, :], axis=-1)
            if float(np.min(dists)) < min_human_sep:
                return False

        return True
