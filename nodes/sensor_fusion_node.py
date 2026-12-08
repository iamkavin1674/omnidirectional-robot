# -*- coding: utf-8 -*-
"""
nodes/sensor_fusion_node.py -- ROS 2 node that subscribes to raw sensor
topics (8 IR, 8 ultrasonic, nav camera obstacle density), fuses them via
``core.fusion.SensorFusion``, and publishes danger score + min range.

Subscriptions
    /ir_sensor_0 ... /ir_sensor_7         sensor_msgs/Range
    /ultrasonic_0 ... /ultrasonic_7       sensor_msgs/Range
    /nav_camera/obstacle_density          std_msgs/Float32

Publications
    /obstacle/danger_score                std_msgs/Float32
    /obstacle/min_range                   std_msgs/Float32
    /obstacle/proximity_factor            std_msgs/Float32
"""

import sys
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range
from std_msgs.msg import Float32

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.fusion import SensorFusion
from config import (
    NUM_IR_SENSORS,
    NUM_ULTRASONIC_SENSORS,
    SENSOR_FUSION_HZ,
)
from nodes import run_node


class SensorFusionNode(Node):
    """Fuse IR + ultrasonic + nav camera into obstacle-awareness topics."""

    def __init__(self) -> None:
        super().__init__("sensor_fusion_node")
        self.get_logger().info("SensorFusionNode starting ...")

        self._fusion = SensorFusion()

        # -- Publishers -----------------------------------
        self._pub_danger = self.create_publisher(Float32, "/obstacle/danger_score", 10)
        self._pub_min_range = self.create_publisher(Float32, "/obstacle/min_range", 10)
        self._pub_proximity = self.create_publisher(
            Float32, "/obstacle/proximity_factor", 10
        )

        # -- IR Subscribers (one per sensor) ---------------
        self._ir_subs = []
        for i in range(NUM_IR_SENSORS):
            topic = f"/ir_sensor_{i}"
            sub = self.create_subscription(
                Range,
                topic,
                lambda msg, idx=i: self._ir_callback(msg, idx),
                10,
            )
            self._ir_subs.append(sub)
            self.get_logger().info(f"  Subscribed to {topic}")

        # -- Ultrasonic Subscribers (one per sensor) -------
        self._us_subs = []
        for i in range(NUM_ULTRASONIC_SENSORS):
            topic = f"/ultrasonic_{i}"
            sub = self.create_subscription(
                Range,
                topic,
                lambda msg, idx=i: self._us_callback(msg, idx),
                10,
            )
            self._us_subs.append(sub)
            self.get_logger().info(f"  Subscribed to {topic}")

        # -- Nav Camera Obstacle Density Subscriber --------
        self.create_subscription(
            Float32,
            "/nav_camera/obstacle_density",
            self._nav_cam_density_cb,
            10,
        )
        self.get_logger().info("  Subscribed to /nav_camera/obstacle_density")

        # -- Timer: publish fused outputs at fixed rate ----
        period = 1.0 / SENSOR_FUSION_HZ
        self._timer = self.create_timer(period, self._publish_fused)

        self.get_logger().info("SensorFusionNode ready.")

    # ------------------------------------------
    #  Callbacks
    # ------------------------------------------

    def _ir_callback(self, msg: Range, sensor_index: int) -> None:
        self._fusion.update_ir(sensor_index, msg.range)

    def _us_callback(self, msg: Range, sensor_index: int) -> None:
        self._fusion.update_ultrasonic(sensor_index, msg.range)

    def _nav_cam_density_cb(self, msg: Float32) -> None:
        """Accept pre-computed obstacle density from navigation camera."""
        self._fusion.update_nav_camera_score(msg.data)

    # ------------------------------------------
    #  Publish Loop
    # ------------------------------------------

    def _publish_fused(self) -> None:
        """Publish the fused danger score, min range, and proximity factor."""
        danger_msg = Float32()
        danger_msg.data = self._fusion.get_danger_score()
        self._pub_danger.publish(danger_msg)

        min_range_msg = Float32()
        min_range_msg.data = self._fusion.get_min_range()
        self._pub_min_range.publish(min_range_msg)

        prox_msg = Float32()
        prox_msg.data = self._fusion.get_proximity_factor()
        self._pub_proximity.publish(prox_msg)


# ------------------------------------------
#  Entry Point
# ------------------------------------------

def main(args=None) -> None:
    run_node(SensorFusionNode, args=args)


if __name__ == "__main__":
    main()
