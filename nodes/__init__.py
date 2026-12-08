# nodes — ROS 2 node executables (navigation, sensor fusion, recovery)

from typing import Optional, Sequence, Type


def run_node(node_cls: Type, args: Optional[Sequence[str]] = None) -> None:
    """Initialize rclpy, spin *node_cls*, and shut down cleanly on SIGINT/SIGTERM."""
    import rclpy
    from rclpy.executors import ExternalShutdownException

    try:
        with rclpy.init(args=list(args) if args is not None else None):
            node = node_cls()
            try:
                rclpy.spin(node)
            finally:
                node.destroy_node()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
