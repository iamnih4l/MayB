"""ROS 2 Jazzy bringup launch file for MayB in the /sim/mayb namespace."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    scenario_arg = DeclareLaunchArgument(
        "scenario_id",
        default_value="scenario_01_anticipatory_handover",
        description="Initial MayB collaborative scenario ID",
    )

    return LaunchDescription(
        [
            scenario_arg,
            Node(
                package="mayb_simulation",
                executable="mujoco_ros2_bridge",
                namespace="/sim/mayb",
                name="mayb_mujoco_bridge",
                parameters=[{"scenario_id": LaunchConfiguration("scenario_id")}],
                output="screen",
            ),
            Node(
                package="mayb_perception",
                executable="perception_node",
                namespace="/sim/mayb",
                name="mayb_perception_node",
                output="screen",
            ),
            Node(
                package="mayb_prediction",
                executable="prediction_node",
                namespace="/sim/mayb",
                name="mayb_prediction_node",
                output="screen",
            ),
            Node(
                package="mayb_robot_control",
                executable="collaboration_safety_node",
                namespace="/sim/mayb",
                name="mayb_collaboration_safety_node",
                output="screen",
            ),
        ]
    )
