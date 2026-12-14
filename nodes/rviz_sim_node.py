# -*- coding: utf-8 -*-
"""
nodes/rviz_sim_node.py -- Lightweight holonomic kinematics & map simulator
for visualizing the Omnidirectional Robot in RViz2.

Subscribes
    /cmd_vel                 geometry_msgs/Twist

Publishes
    /map                     nav_msgs/OccupancyGrid   (1 Hz)
    /odom                    nav_msgs/Odometry        (50 Hz)
    /sim/robot_marker        visualization_msgs/MarkerArray (20 Hz)
    /tf                      map -> odom -> base_link (50 Hz)
"""

import math
import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import Twist
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    BASE_FRAME,
    GRID_RESOLUTION,
    MAP_FRAME,
    NAMED_DESTINATIONS,
    ODOM_FRAME,
    ROBOT_RADIUS,
)
from nodes import run_node


class RvizSimNode(Node):
    """Integrates /cmd_vel holonomically and publishes /map, /odom, TF, and markers."""

    def __init__(self) -> None:
        super().__init__("rviz_sim_node")
        self.get_logger().info("RvizSimNode starting ...")

        # Robot state in odom/map frame
        self._x: float = 0.0
        self._y: float = 0.0
        self._yaw: float = 0.0

        # Latest velocity command
        self._vx: float = 0.0
        self._vy: float = 0.0
        self._wz: float = 0.0
        self._last_cmd_time: float = 0.0
        self._last_step_time: float = time.monotonic()

        # Build office occupancy grid
        self._map_msg = self._build_office_map()

        # QoS for map (transient local for RViz2 + regular for navigation_node)
        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self._pub_map = self.create_publisher(OccupancyGrid, "/map", map_qos)
        self._pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self._pub_markers = self.create_publisher(
            MarkerArray, "/sim/robot_marker", 10
        )
        self._tf_broadcaster = TransformBroadcaster(self)

        self.create_subscription(Twist, "/cmd_vel", self._cmd_vel_cb, 10)

        # Publish initial map immediately, then at 1 Hz
        self._publish_map()
        self.create_timer(1.0, self._publish_map)
        self.create_timer(0.02, self._step_kinematics)  # 50 Hz
        self.create_timer(0.05, self._publish_markers)  # 20 Hz

        self.get_logger().info("RvizSimNode ready — office map & kinematics active.")

    def _build_office_map(self) -> OccupancyGrid:
        """Create a 15m x 9m office floorplan containing all NAMED_DESTINATIONS."""
        res = GRID_RESOLUTION  # 0.05 m/cell
        origin_x = -2.0
        origin_y = -2.0
        width = int(round(15.0 / res))   # 300 cells (-2m .. +13m)
        height = int(round(9.0 / res))   # 180 cells (-2m .. +7m)

        grid = np.zeros((height, width), dtype=np.int8)

        def fill_rect(x0: float, y0: float, x1: float, y1: float) -> None:
            c0 = max(0, int(round((x0 - origin_x) / res)))
            c1 = min(width, int(round((x1 - origin_x) / res)))
            r0 = max(0, int(round((y0 - origin_y) / res)))
            r1 = min(height, int(round((y1 - origin_y) / res)))
            grid[r0:r1, c0:c1] = 100

        # Outer perimeter walls
        fill_rect(-2.0, -2.0, 13.0, -1.85)
        fill_rect(-2.0, 6.85, 13.0, 7.0)
        fill_rect(-2.0, -2.0, -1.85, 7.0)
        fill_rect(12.85, -2.0, 13.0, 7.0)

        # Interior corridor walls (clear of all NAMED_DESTINATIONS)
        fill_rect(2.5, -2.0, 2.7, 2.2)   # reception divider (gap y > 2.2)
        fill_rect(6.5, 1.8, 6.7, 7.0)    # conference/HR divider (gap y < 1.8)
        fill_rect(9.0, -0.5, 9.5, 2.8)   # central office pillar

        msg = OccupancyGrid()
        msg.header.frame_id = MAP_FRAME
        msg.info.resolution = float(res)
        msg.info.width = width
        msg.info.height = height
        msg.info.origin.position.x = origin_x
        msg.info.origin.position.y = origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.flatten().tolist()
        return msg

    def _publish_map(self) -> None:
        self._map_msg.header.stamp = self.get_clock().now().to_msg()
        self._pub_map.publish(self._map_msg)

    def _cmd_vel_cb(self, msg: Twist) -> None:
        self._vx = float(msg.linear.x)
        self._vy = float(msg.linear.y)
        self._wz = float(msg.angular.z)
        self._last_cmd_time = time.monotonic()

    def _step_kinematics(self) -> None:
        now_mono = time.monotonic()
        dt = max(0.0, min(0.1, now_mono - self._last_step_time))
        self._last_step_time = now_mono

        # Safety timeout if cmd_vel stops arriving
        if now_mono - self._last_cmd_time > 0.5:
            vx = vy = wz = 0.0
        else:
            vx, vy, wz = self._vx, self._vy, self._wz

        # Holonomic integration: rotate body-frame (vx, vy) into world frame
        cos_y = math.cos(self._yaw)
        sin_y = math.sin(self._yaw)
        self._x += (vx * cos_y - vy * sin_y) * dt
        self._y += (vx * sin_y + vy * cos_y) * dt
        self._yaw = math.atan2(
            math.sin(self._yaw + wz * dt), math.cos(self._yaw + wz * dt)
        )

        stamp = self.get_clock().now().to_msg()
        qz = math.sin(self._yaw / 2.0)
        qw = math.cos(self._yaw / 2.0)

        # Broadcast map -> odom (identity)
        t_map = TransformStamped()
        t_map.header.stamp = stamp
        t_map.header.frame_id = MAP_FRAME
        t_map.child_frame_id = ODOM_FRAME
        t_map.transform.rotation.w = 1.0

        # Broadcast odom -> base_link
        t_odom = TransformStamped()
        t_odom.header.stamp = stamp
        t_odom.header.frame_id = ODOM_FRAME
        t_odom.child_frame_id = BASE_FRAME
        t_odom.transform.translation.x = self._x
        t_odom.transform.translation.y = self._y
        t_odom.transform.rotation.z = qz
        t_odom.transform.rotation.w = qw
        self._tf_broadcaster.sendTransform([t_map, t_odom])

        # Publish /odom
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = ODOM_FRAME
        odom.child_frame_id = BASE_FRAME
        odom.pose.pose.position.x = self._x
        odom.pose.pose.position.y = self._y
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz
        self._pub_odom.publish(odom)

    def _publish_markers(self) -> None:
        stamp = self.get_clock().now().to_msg()
        qz = math.sin(self._yaw / 2.0)
        qw = math.cos(self._yaw / 2.0)
        markers = MarkerArray()

        # 1. Omnidirectional robot base cylinder
        body = Marker()
        body.header.frame_id = MAP_FRAME
        body.header.stamp = stamp
        body.ns = "robot"
        body.id = 0
        body.type = Marker.CYLINDER
        body.action = Marker.ADD
        body.pose.position.x = self._x
        body.pose.position.y = self._y
        body.pose.position.z = 0.12
        body.pose.orientation.w = 1.0
        body.scale.x = ROBOT_RADIUS * 2.0
        body.scale.y = ROBOT_RADIUS * 2.0
        body.scale.z = 0.24
        body.color.r = 0.15
        body.color.g = 0.65
        body.color.b = 0.95
        body.color.a = 0.95
        markers.markers.append(body)

        # 2. Heading arrow
        arrow = Marker()
        arrow.header.frame_id = MAP_FRAME
        arrow.header.stamp = stamp
        arrow.ns = "robot"
        arrow.id = 1
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.pose.position.x = self._x
        arrow.pose.position.y = self._y
        arrow.pose.position.z = 0.26
        arrow.pose.orientation.z = qz
        arrow.pose.orientation.w = qw
        arrow.scale.x = 0.35
        arrow.scale.y = 0.07
        arrow.scale.z = 0.07
        arrow.color.r = 1.0
        arrow.color.g = 0.85
        arrow.color.b = 0.1
        arrow.color.a = 1.0
        markers.markers.append(arrow)

        # 3. Named destination labels (positioned in open space away from walls)
        label_layout = {
            "reception": ("Reception", 0.0, -0.80),
            "conference_room": ("Conference\nRoom", 4.55, 4.20),
            "hr_room": ("HR\nRoom", 7.85, 1.15),
            "manager_cabin": ("Manager\nCabin", 10.30, 4.55),
        }
        for idx, (name, coords) in enumerate(NAMED_DESTINATIONS.items(), start=10):
            text, lx, ly = label_layout.get(
                name,
                (name.replace("_", " ").title(), float(coords["x"]), float(coords["y"])),
            )
            label = Marker()
            label.header.frame_id = MAP_FRAME
            label.header.stamp = stamp
            label.ns = "destinations"
            label.id = idx
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = lx
            label.pose.position.y = ly
            label.pose.position.z = 0.60
            label.pose.orientation.w = 1.0
            label.scale.z = 0.50
            label.color.r = 0.0
            label.color.g = 0.0
            label.color.b = 0.0
            label.color.a = 1.0
            label.text = text
            markers.markers.append(label)

        self._pub_markers.publish(markers)


def main(args=None) -> None:
    run_node(RvizSimNode, args=args)


if __name__ == "__main__":
    main()
