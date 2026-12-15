"""ROS 2 Jazzy bringup launch file for AURA in the /sim/aura namespace."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    scenario_arg = DeclareLaunchArgument(
        "scenario_id",
        default_value="scenario_01_anticipatory_handover",
        description="Initial AURA collaborative scenario ID",
    )

    return LaunchDescription(
        [
            scenario_arg,
            Node(
                package="aura_simulation",
                executable="mujoco_ros2_bridge",
                namespace="/sim/aura",
                name="aura_mujoco_bridge",
                parameters=[{"scenario_id": LaunchConfiguration("scenario_id")}],
                output="screen",
            ),
            Node(
                package="aura_perception",
                executable="perception_node",
                namespace="/sim/aura",
                name="aura_perception_node",
                output="screen",
            ),
            Node(
                package="aura_prediction",
                executable="prediction_node",
                namespace="/sim/aura",
                name="aura_prediction_node",
                output="screen",
            ),
            Node(
                package="aura_robot_control",
                executable="collaboration_safety_node",
                namespace="/sim/aura",
                name="aura_collaboration_safety_node",
                output="screen",
            ),
        ]
    )
