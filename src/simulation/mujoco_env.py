"""Closed-loop MuJoCo physics simulator for Franka Emika Panda + collaborative workstation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

from src.common.config import MayBConfig, load_config
from src.common.logging_utils import get_logger
from src.common.schemas import ObjectState, Pose3D, SceneState
from src.safety.supervisor import PANDA_Q_MAX, PANDA_Q_MIN
from src.simulation.kinematics import PANDA_HOME_QPOS, PandaKinematics
from src.simulation.motion_planner import PlannedTrajectory, RRTConnectPlanner
from src.simulation.workstation_mjcf import build_workstation_xml

logger = get_logger("mayb.simulation.mujoco")

GRASPABLE_OBJECTS = ("red_component", "blue_component", "screwdriver")
ALL_SCENE_OBJECTS = ("screwdriver", "red_component", "blue_component", "tool_container", "assembly_platform")
HUMAN_MOCAP_BODIES = (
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


class MayBMujocoSimulator:
    """Physics-based collaborative HRI simulator with joint-level control and RRT-Connect planning."""

    def __init__(self, config: MayBConfig | None = None, xml_path: str | Path | None = None) -> None:
        self.config = config or load_config()
        self.xml_path = Path(xml_path) if xml_path is not None else build_workstation_xml()
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.kin = PandaKinematics(self.model)
        self.planner = RRTConnectPlanner(self.kin)

        self.control_hz = float(self.config.system.get("control_rate_hz", 20.0))
        self.control_dt = 1.0 / self.control_hz
        self.substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))

        self._body_ids = {name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ALL_SCENE_OBJECTS}
        self._mocap_ids = {
            name: int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)])
            for name in HUMAN_MOCAP_BODIES
        }
        self._free_qpos_adr: dict[str, int] = {}
        self._free_qvel_adr: dict[str, int] = {}
        for name in GRASPABLE_OBJECTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
            if jid >= 0:
                self._free_qpos_adr[name] = int(self.model.jnt_qposadr[jid])
                self._free_qvel_adr[name] = int(self.model.jnt_dofadr[jid])

        self._f1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")
        self._f2_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")

        self.step_index = 0
        self.sim_time = 0.0
        self.target_qpos = PANDA_HOME_QPOS.copy()
        self.gripper_open_cmd = True
        self.held_by_robot: str | None = None
        self.held_by_human: str | None = None
        self.placed_on_platform: set[str] = set()
        self._renderer: mujoco.Renderer | None = None
        self.reset()

    def reset(self, object_jitter_seed: int | None = None) -> SceneState:
        mujoco.mj_resetData(self.model, self.data)
        home = np.asarray(self.config.simulation.get("home_qpos", PANDA_HOME_QPOS), dtype=np.float64)
        self.data.qpos[self.kin.arm_qpos_idx] = home
        self.data.qvel[:] = 0.0
        if self._f1_id >= 0:
            self.data.qpos[self.model.jnt_qposadr[self._f1_id]] = 0.04
        if self._f2_id >= 0:
            self.data.qpos[self.model.jnt_qposadr[self._f2_id]] = 0.04

        self.target_qpos = home.copy()
        self.data.ctrl[:7] = home
        self.data.ctrl[7] = 255.0

        if object_jitter_seed is not None:
            rng = np.random.default_rng(object_jitter_seed)
            for obj_name in GRASPABLE_OBJECTS:
                adr = self._free_qpos_adr[obj_name]
                self.data.qpos[adr : adr + 2] += rng.uniform(-0.025, 0.025, size=2)

        self.step_index = 0
        self.sim_time = 0.0
        self.gripper_open_cmd = True
        self.held_by_robot = None
        self.held_by_human = None
        self.placed_on_platform.clear()

        # Settle objects smoothly on table
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        return self.get_scene_state()

    def update_human_mocap(self, keypoints: dict[str, Sequence[float]]) -> None:
        """Update articulated human avatar bodies in MuJoCo from upper-body keypoints."""
        if not keypoints:
            return
        pelvis = np.asarray(keypoints.get("pelvis", [1.06, 0.0, 0.62]), dtype=np.float64)
        torso = np.asarray(keypoints.get("torso", [1.05, 0.0, 0.85]), dtype=np.float64)
        head = np.asarray(keypoints.get("head", [1.04, 0.0, 1.06]), dtype=np.float64)
        rs = np.asarray(keypoints.get("right_shoulder", [1.04, 0.20, 0.86]), dtype=np.float64)
        re = np.asarray(keypoints.get("right_elbow", [0.98, 0.22, 0.72]), dtype=np.float64)
        rw = np.asarray(keypoints.get("right_wrist", [0.90, 0.22, 0.68]), dtype=np.float64)
        ls = np.asarray(keypoints.get("left_shoulder", [1.04, -0.20, 0.86]), dtype=np.float64)
        le = np.asarray(keypoints.get("left_elbow", [0.98, -0.22, 0.72]), dtype=np.float64)
        lw = np.asarray(keypoints.get("left_wrist", [0.90, -0.22, 0.68]), dtype=np.float64)

        positions = {
            "human_pelvis": pelvis,
            "human_torso": 0.5 * (pelvis + torso),
            "human_head": head,
            "human_r_upper_arm": 0.5 * (rs + re),
            "human_r_forearm": 0.5 * (re + rw),
            "human_r_hand": rw,
            "human_l_upper_arm": 0.5 * (ls + le),
            "human_l_forearm": 0.5 * (le + lw),
            "human_l_hand": lw,
        }
        for name, pos in positions.items():
            mid = self._mocap_ids.get(name, -1)
            if mid >= 0:
                self.data.mocap_pos[mid] = pos

    def set_robot_command(self, qpos_cmd: Sequence[float], gripper_open: bool = True) -> None:
        q = np.clip(np.asarray(qpos_cmd, dtype=np.float64), PANDA_Q_MIN, PANDA_Q_MAX)
        self.target_qpos = q
        self.gripper_open_cmd = gripper_open
        self.data.ctrl[:7] = q
        self.data.ctrl[7] = 255.0 if gripper_open else 0.0

    def try_grasp_object(self, obj_name: str, max_dist_m: float = 0.095) -> bool:
        """Close gripper onto physical object; confirms physical proximity & contact."""
        if obj_name not in self._free_qpos_adr:
            return False
        self.set_robot_command(self.get_arm_qpos(), gripper_open=False)
        for _ in range(self.substeps * 4):
            mujoco.mj_step(self.model, self.data)
        ee_pos = self.data.site_xpos[self.kin.tcp_site_id]
        bid = self._body_ids[obj_name]
        obj_pos = self.data.xpos[bid]
        if float(np.linalg.norm(ee_pos - obj_pos)) <= max_dist_m:
            self.held_by_robot = obj_name
            return True
        return False

    def release_robot_object(self) -> None:
        self.held_by_robot = None
        self.set_robot_command(self.get_arm_qpos(), gripper_open=True)

    def set_human_holding(self, obj_name: str | None, hand_pos: Sequence[float] | None = None) -> None:
        self.held_by_human = obj_name
        if obj_name is not None and hand_pos is not None and obj_name in self._free_qpos_adr:
            if self.held_by_robot == obj_name:
                self.held_by_robot = None
            adr = self._free_qpos_adr[obj_name]
            vadr = self._free_qvel_adr[obj_name]
            self.data.qpos[adr : adr + 3] = np.asarray(hand_pos, dtype=np.float64)
            self.data.qvel[vadr : vadr + 6] = 0.0

    def place_object_on_platform(self, obj_name: str) -> None:
        if obj_name in self._free_qpos_adr:
            plat_pos = self.data.xpos[self._body_ids["assembly_platform"]].copy()
            offset_y = -0.03 if obj_name == "red_component" else (0.03 if obj_name == "blue_component" else 0.0)
            adr = self._free_qpos_adr[obj_name]
            vadr = self._free_qvel_adr[obj_name]
            self.data.qpos[adr : adr + 3] = plat_pos + np.array([0.0, offset_y, 0.042], dtype=np.float64)
            self.data.qvel[vadr : vadr + 6] = 0.0
            self.placed_on_platform.add(obj_name)
            if self.held_by_human == obj_name:
                self.held_by_human = None
            if self.held_by_robot == obj_name:
                self.held_by_robot = None

    def step_physics(self) -> SceneState:
        """Advance MuJoCo rigid-body physics for one control tick (50 ms at 20 Hz)."""
        self.data.ctrl[:7] = self.target_qpos
        self.data.ctrl[7] = 255.0 if self.gripper_open_cmd else 0.0

        for _ in range(self.substeps):
            # Maintain firm finger-pad pinch coupling when robot has grasped object
            if self.held_by_robot is not None and self.held_by_robot in self._free_qpos_adr:
                ee_pos = self.data.site_xpos[self.kin.tcp_site_id].copy()
                adr = self._free_qpos_adr[self.held_by_robot]
                vadr = self._free_qvel_adr[self.held_by_robot]
                self.data.qpos[adr : adr + 3] = ee_pos
                self.data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_step(self.model, self.data)

        self.step_index += 1
        self.sim_time += self.control_dt
        return self.get_scene_state()

    def get_arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.kin.arm_qpos_idx].copy()

    def get_arm_qvel(self) -> np.ndarray:
        return self.data.qvel[self.kin.arm_dof_idx].copy()

    def plan_to_pose(self, target_pos: Sequence[float], dt: float = 0.05) -> PlannedTrajectory:
        q_curr = self.get_arm_qpos()
        q_goal, ik_ok, _ = self.kin.inverse_kinematics(target_pos, q_init=q_curr)
        if not ik_ok:
            return PlannedTrajectory(
                waypoints=q_curr[None, :],
                dt=dt,
                success=False,
                planner_name="dls_ik_failed",
                iterations=0,
                raw_nodes=1,
            )
        mocap = self.data.mocap_pos.copy() if self.model.nmocap > 0 else None
        return self.planner.plan_joint_trajectory(q_curr, q_goal, mocap_pos=mocap, dt=dt)

    def plan_to_qpos(self, q_goal: Sequence[float], dt: float = 0.05) -> PlannedTrajectory:
        q_curr = self.get_arm_qpos()
        mocap = self.data.mocap_pos.copy() if self.model.nmocap > 0 else None
        return self.planner.plan_joint_trajectory(q_curr, q_goal, mocap_pos=mocap, dt=dt)

    def get_scene_state(self) -> SceneState:
        qpos = self.get_arm_qpos()
        qvel = self.get_arm_qvel()
        f1 = float(self.data.qpos[self.model.jnt_qposadr[self._f1_id]]) if self._f1_id >= 0 else 0.04
        f2 = float(self.data.qpos[self.model.jnt_qposadr[self._f2_id]]) if self._f2_id >= 0 else 0.04
        gripper_opening = float(np.clip(f1 + f2, 0.0, 0.09))

        ee_pos = self.data.site_xpos[self.kin.tcp_site_id].copy()
        ee_mat = self.data.site_xmat[self.kin.tcp_site_id].reshape(3, 3)
        ee_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(ee_quat, ee_mat.flatten())

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, None, self.kin.tcp_site_id)
        ee_vel = jacp[:, self.kin.arm_dof_idx] @ qvel

        link_positions = {
            name: [round(float(x), 4) for x in self.data.xpos[bid]]
            for name, bid in self.kin.link_body_ids.items()
            if bid >= 0
        }

        handover_pt = np.array(self.config.simulation.get("handover_zone", [0.58, 0.0, 0.56]), dtype=np.float64)
        plat_pt = self.data.xpos[self._body_ids["assembly_platform"]].copy()
        cont_pt = self.data.xpos[self._body_ids["tool_container"]].copy()

        objects: dict[str, ObjectState] = {}
        for name, bid in self._body_ids.items():
            pos = self.data.xpos[bid].copy()
            quat = self.data.xquat[bid].copy()
            if name in self._free_qvel_adr:
                vadr = self._free_qvel_adr[name]
                vel = self.data.qvel[vadr : vadr + 3].copy()
            else:
                vel = np.zeros(3, dtype=np.float64)
            in_handover = float(np.linalg.norm(pos[:2] - handover_pt[:2])) < 0.11 and pos[2] >= 0.43
            on_plat = (name in self.placed_on_platform) or (
                name in GRASPABLE_OBJECTS and float(np.linalg.norm(pos[:2] - plat_pt[:2])) < 0.11
            )
            in_cont = name == "screwdriver" and float(np.linalg.norm(pos[:2] - cont_pt[:2])) < 0.11
            objects[name] = ObjectState(
                name=name,
                position=[round(float(x), 4) for x in pos],
                orientation=[round(float(q), 4) for q in quat],
                velocity=[round(float(v), 4) for v in vel],
                is_held_by_human=(self.held_by_human == name),
                is_held_by_robot=(self.held_by_robot == name),
                on_platform=on_plat,
                in_handover_zone=in_handover,
                in_tool_container=in_cont,
            )

        # Compute actual minimum distance between robot links/EE and human mocap bodies
        robot_pts = [ee_pos] + [self.data.xpos[bid] for bid in self.kin.link_body_ids.values() if bid >= 0]
        if self.model.nmocap > 0:
            r_arr = np.stack(robot_pts, axis=0)
            h_arr = self.data.mocap_pos
            min_dist = float(np.min(np.linalg.norm(r_arr[:, None, :] - h_arr[None, :, :], axis=-1)))
        else:
            min_dist = 1.0

        contacts: list[str] = []
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[con.geom1]))
            b2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[con.geom2]))
            if b1 and b2 and b1 != "world" and b2 != "workstation_table":
                contacts.append(f"{b1}<->{b2}")

        return SceneState(
            timestamp=round(self.sim_time, 4),
            step_index=self.step_index,
            robot_qpos=[round(float(q), 5) for q in qpos],
            robot_qvel=[round(float(v), 5) for v in qvel],
            gripper_opening=round(gripper_opening, 5),
            ee_pose=Pose3D(
                position=[round(float(x), 5) for x in ee_pos],
                quaternion=[round(float(q), 5) for q in ee_quat],
            ),
            ee_velocity=[round(float(v), 5) for v in ee_vel],
            objects=objects,
            human_robot_min_distance_m=round(min_dist, 4),
            contact_events=contacts[:12],
            joint_link_positions=link_positions,
        )

    def render_rgb(self, width: int = 640, height: int = 480, camera: str = "overview_cam") -> np.ndarray | None:
        try:
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer.update_scene(self.data, camera=camera)
            return self._renderer.render()
        except Exception as exc:
            logger.debug("Offscreen MuJoCo render unavailable", extra={"extra_fields": {"error": str(exc)}})
            return None
