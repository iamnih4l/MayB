"""ROS 2 collaboration decision and independent safety supervisor node (/sim/aura)."""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from aura_interfaces.msg import CollaborationDecision as CollaborationDecisionMsg
from aura_interfaces.msg import SafetyStatus as SafetyStatusMsg
from aura_interfaces.srv import EmergencyStop

from src.safety.supervisor import SafetySupervisor


class AuraCollaborationSafetyNode(Node):
    def __init__(self) -> None:
        super().__init__("aura_collaboration_safety_node", namespace="/sim/aura")
        self.safety = SafetySupervisor()
        self.pub_traj = self.create_publisher(JointTrajectory, "/sim/aura/panda_arm_controller/joint_trajectory", 10)
        self.pub_safety = self.create_publisher(SafetyStatusMsg, "/sim/aura/safety_status", 10)
        self.pub_decision = self.create_publisher(CollaborationDecisionMsg, "/sim/aura/collaboration_decision", 10)
        self.srv_estop = self.create_service(EmergencyStop, "/sim/aura/emergency_stop", self._handle_estop)
        self.sub_js = self.create_subscription(JointState, "/sim/aura/joint_states", self._on_joint_state, 10)
        self.current_qpos = [0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785]

    def _on_joint_state(self, msg: JointState) -> None:
        if len(msg.position) >= 7:
            self.current_qpos = list(msg.position[:7])

    def _handle_estop(self, req: EmergencyStop.Request, resp: EmergencyStop.Response) -> EmergencyStop.Response:
        if req.engage:
            self.safety.trigger_estop(req.reason or "ros2_service_estop")
            traj = JointTrajectory()
            traj.joint_names = [f"panda_joint{i}" for i in range(1, 8)]
            pt = JointTrajectoryPoint()
            pt.positions = list(self.current_qpos)
            traj.points.append(pt)
            self.pub_traj.publish(traj)
            resp.success = True
            resp.message = "Simulation E-Stop engaged"
        else:
            self.safety.estop_active = False
            resp.success = True
            resp.message = "Simulation E-Stop cleared"
        return resp


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AuraCollaborationSafetyNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
