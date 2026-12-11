# -*- coding: utf-8 -*-
"""
launch/navigation_launch.py -- ROS 2 Lyrical Luth launch file that brings up:

  1. slam_toolbox  (online_async_launch.py with custom params, if installed)
  2. sensor_fusion_node
  3. navigation_node
  4. recovery_node
  5. cmd_vel_mux_node
  6. camera_node          (Logitech C270 -- unified threaded node)
  7. receptionist_node
  8. llm_node             (Gemini AI greeting service)
  9. tts_node             (Text-to-speech service)

Usage
-----
    ros2 launch launch/navigation_launch.py
    # or when built as a ROS 2 package:
    ros2 launch welcoming_robot navigation_launch.py
"""

import os
import sys

from ament_index_python.packages import (
    PackageNotFoundError,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # -- Paths -----------------------------------------
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_slam_params = os.path.join(project_dir, "config", "slam_toolbox_params.yaml")
    if os.path.isfile(local_slam_params):
        slam_params_file = local_slam_params
    else:
        slam_params_file = os.path.join(
            get_package_share_directory("welcoming_robot"),
            "config",
            "slam_toolbox_params.yaml",
        )
    nodes_dir = os.path.join(project_dir, "nodes")
    use_source_scripts = os.path.isdir(nodes_dir)

    # -- Launch arguments ------------------------------
    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use simulation clock (set true for Gazebo).",
    )
    use_sim_time = LaunchConfiguration("use_sim_time")

    # -- 1. SLAM Toolbox --------------------------------
    slam_toolbox_action = None
    try:
        slam_share = get_package_share_directory("slam_toolbox")
        slam_toolbox_action = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(slam_share, "launch", "online_async_launch.py")
            ),
            launch_arguments={
                "slam_params_file": slam_params_file,
                "use_sim_time": use_sim_time,
            }.items(),
        )
    except PackageNotFoundError:
        slam_toolbox_action = LogInfo(
            msg="slam_toolbox package not found — skipping SLAM Toolbox launch."
        )

    # -- Helper: build node action (source script or installed package) --
    def _node_action(script_name: str, executable_name: str):
        if use_source_scripts:
            return ExecuteProcess(
                cmd=[
                    sys.executable,
                    os.path.join(nodes_dir, script_name),
                    "--ros-args",
                    "-p",
                    ["use_sim_time:=", use_sim_time],
                ],
                name=executable_name,
                output="screen",
            )
        return Node(
            package="welcoming_robot",
            executable=executable_name,
            name=executable_name,
            output="screen",
            parameters=[{"use_sim_time": use_sim_time}],
        )

    # -- 2-9. All project nodes -------------------------
    node_specs = [
        ("sensor_fusion_node.py", "sensor_fusion_node"),
        ("navigation_node.py", "navigation_node"),
        ("recovery_node.py", "recovery_node"),
        ("cmd_vel_mux_node.py", "cmd_vel_mux_node"),
        ("camera_node.py", "camera_node"),
        ("receptionist_node.py", "receptionist_node"),
        ("llm_node.py", "llm_node"),
        ("tts_node.py", "tts_node"),
        ("stt_node.py", "stt_node"),
    ]

    # -- Assemble --------------------------------------
    ld = LaunchDescription()
    ld.add_action(use_sim_time_arg)
    ld.add_action(slam_toolbox_action)

    for script_name, executable_name in node_specs:
        ld.add_action(_node_action(script_name, executable_name))

    return ld
