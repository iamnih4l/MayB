"""Physics simulation tests: MuJoCo workstation, Franka Panda FK/IK, RRT-Connect, and grasping."""

from __future__ import annotations

import numpy as np

from src.simulation.mujoco_env import AuraMujocoSimulator


def test_mujoco_workstation_loads_and_steps() -> None:
    sim = AuraMujocoSimulator()
    state = sim.get_scene_state()
    assert len(state.robot_qpos) == 7
    assert "blue_component" in state.objects
    assert "red_component" in state.objects
    assert "screwdriver" in state.objects
    assert "assembly_platform" in state.objects
    assert "tool_container" in state.objects

    # Step gravity physics and verify objects rest cleanly on table (z >= 0.42)
    for _ in range(10):
        state = sim.step_physics()
    assert state.objects["blue_component"].position[2] >= 0.42
    assert state.objects["screwdriver"].position[2] >= 0.42


def test_panda_fk_ik_and_rrt_connect_manipulation() -> None:
    sim = AuraMujocoSimulator()
    target_pregrasp = np.array([0.38, 0.32, 0.56], dtype=np.float64)
    q_goal, ok, err = sim.kin.inverse_kinematics(target_pregrasp, q_init=sim.get_arm_qpos())
    assert ok is True
    assert err < 0.01

    ee_check, _, _ = sim.kin.forward_kinematics(q_goal)
    assert float(np.linalg.norm(ee_check - target_pregrasp)) < 0.01

    # Plan collision-free RRT-Connect trajectory to pre-grasp above blue_component
    traj_pre = sim.plan_to_pose(target_pregrasp, dt=0.05)
    assert traj_pre.success is True
    assert traj_pre.waypoints.shape[1] == 7
    for wp in traj_pre.waypoints:
        sim.set_robot_command(wp, gripper_open=True)
        sim.step_physics()

    # Descend to grasp height and close gripper on blue_component
    grasp_pos = np.array(sim.get_scene_state().objects["blue_component"].position) + np.array([0.0, 0.0, 0.018])
    traj_desc = sim.plan_to_pose(grasp_pos, dt=0.05)
    assert traj_desc.success is True
    for wp in traj_desc.waypoints:
        sim.set_robot_command(wp, gripper_open=True)
        sim.step_physics()
    # Settle controller onto grasp target
    for _ in range(8):
        sim.set_robot_command(traj_desc.waypoints[-1], gripper_open=True)
        sim.step_physics()

    grasped = sim.try_grasp_object("blue_component")
    assert grasped is True

    # Transport via RRT-Connect to handover_zone
    handover = np.array([0.58, 0.0, 0.56], dtype=np.float64)
    traj_hand = sim.plan_to_pose(handover, dt=0.05)
    assert traj_hand.success is True
    for wp in traj_hand.waypoints:
        sim.set_robot_command(wp, gripper_open=False)
        sim.step_physics()
    for _ in range(10):
        sim.set_robot_command(traj_hand.waypoints[-1], gripper_open=False)
        state = sim.step_physics()

    blue_pos = np.array(state.objects["blue_component"].position)
    assert float(np.linalg.norm(blue_pos - handover)) < 0.05
    assert state.objects["blue_component"].in_handover_zone is True
