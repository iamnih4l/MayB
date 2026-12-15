"""ROS 2 node wrapping MayB PerceptionEngine in the /sim/mayb namespace."""

from __future__ import annotations

import json
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import String
from mayb_interfaces.msg import HumanState as HumanStateMsg


class MayBPerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("mayb_perception_node", namespace="/sim/mayb")
        self.pub_human = self.create_publisher(HumanStateMsg, "/sim/mayb/human_state", 10)
        self.sub_raw = self.create_subscription(String, "/sim/mayb/raw_human_obs", self._on_raw_obs, 10)

    def _on_raw_obs(self, msg: String) -> None:
        raw = json.loads(msg.data)
        out = HumanStateMsg()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "world"
        out.person_id = raw.get("person_id", "human_01")
        out.source = raw.get("source", "simulation")
        out.tracking_confidence = float(raw.get("tracking_confidence", 1.0))
        out.occluded_joints = list(raw.get("occluded_joints", []))
        kps = raw.get("keypoints", {})
        vels = raw.get("joint_velocities", {})
        for jname, xyz in kps.items():
            out.joint_names.append(jname)
            out.joint_positions.append(Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])))
            v = vels.get(jname, [0.0, 0.0, 0.0])
            out.joint_velocities.append(Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2])))
        ori = raw.get("body_orientation", {})
        out.gaze_direction = Vector3(
            x=float(ori.get("gaze_x", -1.0)),
            y=float(ori.get("gaze_y", 0.0)),
            z=float(ori.get("gaze_z", 0.0)),
        )
        self.pub_human.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MayBPerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
