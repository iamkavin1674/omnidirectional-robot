"""
core/omni_controller.py — Regulated Pure Pursuit controller adapted
for omnidirectional (holonomic) drive.

Computes ``geometry_msgs/Twist`` commands with ``linear.x`` (forward),
``linear.y`` (lateral), and ``angular.z`` (yaw correction).
"""

import math
from typing import List, Optional, Tuple

from geometry_msgs.msg import Twist

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    MAX_LINEAR_SPEED,
    MAX_ANGULAR_SPEED,
    LOOKAHEAD_DISTANCE,
    GOAL_TOLERANCE,
    HEADING_KP,
    APPROACH_VELOCITY_SCALING,
    REGULATE_MIN_SPEED,
)
from utils.geometry import euclidean_distance, normalize_angle


class OmniController:
    """Regulated Pure Pursuit — holonomic variant."""

    def __init__(
        self,
        lookahead: float = LOOKAHEAD_DISTANCE,
        goal_tol: float = GOAL_TOLERANCE,
        max_lin: float = MAX_LINEAR_SPEED,
        max_ang: float = MAX_ANGULAR_SPEED,
        heading_kp: float = HEADING_KP,
        approach_scale: float = APPROACH_VELOCITY_SCALING,
        min_speed: float = REGULATE_MIN_SPEED,
    ):
        self.lookahead = lookahead
        self.goal_tol = goal_tol
        self.max_lin = max_lin
        self.max_ang = max_ang
        self.heading_kp = heading_kp
        self.approach_scale = approach_scale
        self.min_speed = min_speed

    # ──────────────────────────────────────────
    #  Lookahead Point Selection
    # ──────────────────────────────────────────

    def find_lookahead_point(
        self,
        robot_x: float,
        robot_y: float,
        path: List[Tuple[float, float]],
    ) -> Tuple[Optional[Tuple[float, float]], int]:
        """
        Find a lookahead point along the polyline *path* at distance
        ``self.lookahead`` ahead of the robot's closest projection.

        Returns
        -------
        (target_point, path_index) — or (None, -1) if no valid point.
        """
        if not path:
            return None, -1
        if len(path) == 1:
            return path[0], 0

        # If within lookahead of the final goal, aim directly at the goal
        gx, gy = path[-1]
        if euclidean_distance(robot_x, robot_y, gx, gy) <= self.lookahead:
            return (gx, gy), len(path) - 1

        # 1. Find the closest point on any segment of the path
        best_dist = float("inf")
        best_seg = 0
        best_t = 0.0
        for i in range(len(path) - 1):
            ax, ay = path[i]
            bx, by = path[i + 1]
            abx, aby = bx - ax, by - ay
            len_sq = abx * abx + aby * aby
            if len_sq <= 1e-12:
                t = 0.0
            else:
                t = max(
                    0.0,
                    min(1.0, ((robot_x - ax) * abx + (robot_y - ay) * aby) / len_sq),
                )
            px, py = ax + t * abx, ay + t * aby
            d = math.hypot(robot_x - px, robot_y - py)
            if d < best_dist:
                best_dist = d
                best_seg = i
                best_t = t

        # 2. Walk forward from best_seg to intersect the lookahead circle
        r = self.lookahead
        for i in range(best_seg, len(path) - 1):
            ax, ay = path[i]
            bx, by = path[i + 1]
            dx, dy = bx - ax, by - ay
            fx, fy = ax - robot_x, ay - robot_y

            a = dx * dx + dy * dy
            if a <= 1e-12:
                continue
            b = 2.0 * (fx * dx + fy * dy)
            c = (fx * fx + fy * fy) - r * r
            disc = b * b - 4.0 * a * c
            if disc < 0.0:
                continue

            sqrt_disc = math.sqrt(disc)
            t_min = best_t if i == best_seg else 0.0
            # Prefer the forward-most intersection on this segment
            for t_cand in ((-b + sqrt_disc) / (2.0 * a), (-b - sqrt_disc) / (2.0 * a)):
                if t_min <= t_cand <= 1.0:
                    return (ax + t_cand * dx, ay + t_cand * dy), i + 1

        # Fallback: aim at the next vertex ahead of the closest projection
        next_idx = min(best_seg + 1, len(path) - 1)
        return path[next_idx], next_idx

    # ──────────────────────────────────────────
    #  Velocity Computation
    # ──────────────────────────────────────────

    def compute_velocity(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        target_x: float,
        target_y: float,
        goal_x: float,
        goal_y: float,
        proximity_factor: float = 1.0,
    ) -> Twist:
        """
        Compute the holonomic Twist to move toward the target point.

        Parameters
        ----------
        robot_x, robot_y, robot_yaw : current robot pose in the map frame.
        target_x, target_y : lookahead point on the path.
        goal_x, goal_y : final goal position (for approach scaling).
        proximity_factor : 0.0–1.0 speed multiplier from sensor fusion
            (1.0 = clear, 0.0 = obstacle at stop distance).

        Returns
        -------
        geometry_msgs/Twist with vx, vy, wz.
        """
        twist = Twist()

        # ── Vector from robot to target in the WORLD frame ──
        dx_world = target_x - robot_x
        dy_world = target_y - robot_y
        dist_to_target = math.hypot(dx_world, dy_world)

        if dist_to_target < 1e-6:
            return twist  # zero twist

        # ── Rotate into the ROBOT frame ──
        cos_yaw = math.cos(-robot_yaw)
        sin_yaw = math.sin(-robot_yaw)
        dx_robot = cos_yaw * dx_world - sin_yaw * dy_world
        dy_robot = sin_yaw * dx_world + cos_yaw * dy_world

        # ── Normalise direction and scale to max speed ──
        direction_mag = math.hypot(dx_robot, dy_robot)
        vx = (dx_robot / direction_mag) * self.max_lin
        vy = (dy_robot / direction_mag) * self.max_lin

        # ── Heading error → angular.z ──
        desired_yaw = math.atan2(dy_world, dx_world)
        yaw_error = normalize_angle(desired_yaw - robot_yaw)
        wz = self.heading_kp * yaw_error
        wz = max(-self.max_ang, min(self.max_ang, wz))

        # ── Approach velocity scaling (slow down near goal) ──
        dist_to_goal = euclidean_distance(robot_x, robot_y, goal_x, goal_y)
        if dist_to_goal < self.approach_scale:
            scale = max(dist_to_goal / self.approach_scale, 0.0)
            # Keep a minimum speed unless we are truly at the goal
            if dist_to_goal > self.goal_tol:
                scale = max(scale, self.min_speed / self.max_lin)
            else:
                scale = 0.0
            vx *= scale
            vy *= scale
            wz *= scale

        # ── Obstacle proximity regulation ──
        vx *= proximity_factor
        vy *= proximity_factor
        # Don't reduce angular speed as aggressively — the robot still
        # needs to turn to avoid obstacles.
        wz *= max(proximity_factor, 0.3)

        # ── Clamp final values ──
        speed = math.hypot(vx, vy)
        if speed > self.max_lin:
            ratio = self.max_lin / speed
            vx *= ratio
            vy *= ratio
        wz = max(-self.max_ang, min(self.max_ang, wz))

        twist.linear.x = vx
        twist.linear.y = vy
        twist.angular.z = wz
        return twist

    # ──────────────────────────────────────────
    #  Goal Check
    # ──────────────────────────────────────────

    def is_goal_reached(
        self,
        robot_x: float,
        robot_y: float,
        goal_x: float,
        goal_y: float,
    ) -> bool:
        """Return True when the robot is within goal tolerance."""
        return euclidean_distance(robot_x, robot_y, goal_x, goal_y) < self.goal_tol

    # ──────────────────────────────────────────
    #  Static helper: stop command
    # ──────────────────────────────────────────

    @staticmethod
    def stop() -> Twist:
        """Return a zero-velocity Twist."""
        return Twist()
