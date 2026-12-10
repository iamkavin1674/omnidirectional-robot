"""
utils/path.py — Path post-processing: pruning, smoothing, collinear
compression, and conversion to a ROS ``nav_msgs/Path`` message.
"""

import math
from typing import List, Tuple

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from builtin_interfaces.msg import Time

from utils.geometry import point_to_segment_distance


# ──────────────────────────────────────────────
#  Pruning
# ──────────────────────────────────────────────

def prune_path(
    waypoints: List[Tuple[float, float]],
    min_distance: float = 0.03,
) -> List[Tuple[float, float]]:
    """
    Remove consecutive waypoints that are closer than *min_distance*.

    The first and last points are always kept.
    """
    if len(waypoints) <= 2:
        return list(waypoints)

    pruned = [waypoints[0]]
    for pt in waypoints[1:-1]:
        if math.hypot(pt[0] - pruned[-1][0], pt[1] - pruned[-1][1]) >= min_distance:
            pruned.append(pt)
    pruned.append(waypoints[-1])
    return pruned


# ──────────────────────────────────────────────
#  Gradient-Descent Smoothing
# ──────────────────────────────────────────────

def smooth_path(
    waypoints: List[Tuple[float, float]],
    weight_data: float = 0.1,
    weight_smooth: float = 0.3,
    tolerance: float = 1e-5,
    max_iterations: int = 1000,
) -> List[Tuple[float, float]]:
    """
    Apply gradient-descent path smoothing.

    The algorithm iteratively adjusts interior waypoints, balancing two
    objectives:

    * **data term** — keep points close to their original positions.
    * **smooth term** — minimise the second derivative along the path.

    The first and last waypoints are fixed (start / goal).

    Parameters
    ----------
    waypoints : ordered list of (x, y) tuples.
    weight_data : strength of the data term (α).
    weight_smooth : strength of the smooth term (β).
    tolerance : convergence threshold on total change.
    max_iterations : hard cap to prevent runaway loops.

    Returns
    -------
    Smoothed list of (x, y) tuples.
    """
    if len(waypoints) <= 2:
        return list(waypoints)

    # Work on a mutable copy
    path = [list(p) for p in waypoints]
    original = [list(p) for p in waypoints]

    for _ in range(max_iterations):
        total_change = 0.0
        for i in range(1, len(path) - 1):
            for dim in range(2):
                before = path[i][dim]
                path[i][dim] += weight_data * (original[i][dim] - path[i][dim])
                path[i][dim] += weight_smooth * (
                    path[i - 1][dim] + path[i + 1][dim] - 2.0 * path[i][dim]
                )
                total_change += abs(path[i][dim] - before)

        if total_change < tolerance:
            break

    return [tuple(p) for p in path]


# ──────────────────────────────────────────────
#  Collinear Compression
# ──────────────────────────────────────────────

def simplify_collinear(
    waypoints: List[Tuple[float, float]],
    angle_threshold: float = 0.15,
    max_deviation: float = 0.03,
) -> List[Tuple[float, float]]:
    """
    Remove nearly-collinear interior points while preserving curves and corners.

    Uses Ramer-Douglas-Peucker simplification bounded by *max_deviation*
    (metres) so gradual curves around obstacles are never collapsed across walls,
    then prunes vertices whose turn angle relative to the last kept point is
    below *angle_threshold* only when deviation stays within *max_deviation*.
    """
    if len(waypoints) <= 2:
        return list(waypoints)

    # Iterative Ramer-Douglas-Peucker to guarantee bounded path deviation
    keep = [False] * len(waypoints)
    keep[0] = True
    keep[-1] = True
    stack = [(0, len(waypoints) - 1)]

    while stack:
        start_idx, end_idx = stack.pop()
        if end_idx - start_idx <= 1:
            continue
        ax, ay = waypoints[start_idx]
        bx, by = waypoints[end_idx]
        max_d = -1.0
        farthest_idx = -1
        for i in range(start_idx + 1, end_idx):
            d = point_to_segment_distance(
                waypoints[i][0], waypoints[i][1], ax, ay, bx, by
            )
            if d > max_d:
                max_d = d
                farthest_idx = i

        if max_d > max_deviation and farthest_idx != -1:
            keep[farthest_idx] = True
            stack.append((start_idx, farthest_idx))
            stack.append((farthest_idx, end_idx))

    rdp_points = [pt for pt, k in zip(waypoints, keep) if k]
    if len(rdp_points) <= 2 or angle_threshold <= 0.0:
        return rdp_points

    # Optional tiny-angle cleanup that never exceeds max_deviation
    simplified = [rdp_points[0]]
    for i in range(1, len(rdp_points) - 1):
        a = simplified[-1]
        b = rdp_points[i]
        c = rdp_points[i + 1]
        heading_ab = math.atan2(b[1] - a[1], b[0] - a[0])
        heading_bc = math.atan2(c[1] - b[1], c[0] - b[0])
        delta = abs(_normalize(heading_bc - heading_ab))
        dev = point_to_segment_distance(b[0], b[1], a[0], a[1], c[0], c[1])
        if delta >= angle_threshold or dev > max_deviation:
            simplified.append(b)
    simplified.append(rdp_points[-1])
    return simplified


def _normalize(angle: float) -> float:
    """Wrap angle into [-π, π]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


# ──────────────────────────────────────────────
#  ROS Message Conversion
# ──────────────────────────────────────────────

def waypoints_to_path_msg(
    waypoints: List[Tuple[float, float]],
    frame_id: str = "map",
    stamp: Time | None = None,
) -> RosPath:
    """
    Convert a list of (x, y) tuples into a ``nav_msgs/Path`` message.

    Each waypoint becomes a ``PoseStamped`` with orientation pointing
    toward the next waypoint (last pose keeps the penultimate heading).
    """
    path_msg = RosPath()
    path_msg.header.frame_id = frame_id
    if stamp is not None:
        path_msg.header.stamp = stamp

    for i, (x, y) in enumerate(waypoints):
        pose = PoseStamped()
        pose.header.frame_id = frame_id
        if stamp is not None:
            pose.header.stamp = stamp
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = 0.0

        # Orientation: face toward the next waypoint
        if i < len(waypoints) - 1:
            nx, ny = waypoints[i + 1]
            yaw = math.atan2(ny - y, nx - x)
        else:
            # last point — keep previous heading
            if len(waypoints) >= 2:
                px, py = waypoints[-2]
                yaw = math.atan2(y - py, x - px)
            else:
                yaw = 0.0

        # Convert yaw → quaternion (only z-axis rotation)
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)

        path_msg.poses.append(pose)

    return path_msg
