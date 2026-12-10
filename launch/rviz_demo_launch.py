# -*- coding: utf-8 -*-
"""
launch/rviz_demo_launch.py -- Launch the RViz2 kinematics simulation demo:

  1. rviz_sim_node       (office map + holonomic /cmd_vel -> /odom + TF + markers)
  2. sensor_fusion_node
  3. navigation_node
  4. recovery_node
  5. cmd_vel_mux_node
  6. rviz2               (pre-configured with Map, PlannedPath, TF, 2D Goal Pose)

Usage
-----
    ros2 launch welcoming_robot rviz_demo_launch.py
    # or directly:
    ros2 launch launch/rviz_demo_launch.py
"""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_rviz = os.path.join(project_dir, "config", "rviz_demo.rviz")
    if os.path.isfile(local_rviz):
        rviz_config = local_rviz
    else:
        rviz_config = os.path.join(
            get_package_share_directory("welcoming_robot"),
            "config",
            "rviz_demo.rviz",
        )

    nodes_dir = os.path.join(project_dir, "nodes")
    use_source_scripts = os.path.isdir(nodes_dir)

    def _node_action(script_name: str, executable_name: str):
        if use_source_scripts:
            return ExecuteProcess(
                cmd=[sys.executable, os.path.join(nodes_dir, script_name)],
                name=executable_name,
                output="screen",
            )
        return Node(
            package="welcoming_robot",
            executable=executable_name,
            name=executable_name,
            output="screen",
        )

    node_specs = [
        ("rviz_sim_node.py", "rviz_sim_node"),
        ("sensor_fusion_node.py", "sensor_fusion_node"),
        ("navigation_node.py", "navigation_node"),
        ("recovery_node.py", "recovery_node"),
        ("cmd_vel_mux_node.py", "cmd_vel_mux_node"),
    ]

    ld = LaunchDescription()
    for script_name, executable_name in node_specs:
        ld.add_action(_node_action(script_name, executable_name))

    ld.add_action(
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_config],
            output="screen",
        )
    )

    return ld
