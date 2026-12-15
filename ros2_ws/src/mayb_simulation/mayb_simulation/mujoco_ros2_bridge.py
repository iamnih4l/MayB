"""ROS 2 bridge streaming MuJoCo simulation joint states & human observations under /sim/mayb."""

from __future__ import annotations

import json
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory

from src.simulation.mujoco_env import MayBMujocoSimulator
from src.simulation.scenarios import HumanScenarioEngine


class MayBMujocoRos2Bridge(Node):
    def __init__(self) -> None:
        super().__init__("mayb_mujoco_bridge", namespace="/sim/mayb")
        self.sim = MayBMujocoSimulator()
        self.scenario = HumanScenarioEngine()
        self.scenario.reset("scenario_01_anticipatory_handover")
        self.pub_js = self.create_publisher(JointState, "/sim/mayb/joint_states", 10)
        self.pub_raw = self.create_publisher(String, "/sim/mayb/raw_human_obs", 10)
        self.sub_traj = self.create_subscription(
            JointTrajectory, "/sim/mayb/panda_arm_controller/joint_trajectory", self._on_traj, 10
        )
        self.timer = self.create_timer(0.05, self._tick)

    def _on_traj(self, msg: JointTrajectory) -> None:
        if msg.points:
            self.sim.set_robot_command(msg.points[0].positions[:7], gripper_open=True)

    def _tick(self) -> None:
        obs = self.scenario.step(dt=0.05)
        self.sim.update_human_mocap(obs["keypoints"])
        scene = self.sim.step_physics()

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = [f"panda_joint{i}" for i in range(1, 8)]
        js.position = scene.robot_qpos
        js.velocity = scene.robot_qvel
        self.pub_js.publish(js)

        raw = String()
        raw.data = json.dumps(obs)
        self.pub_raw.publish(raw)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MayBMujocoRos2Bridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
