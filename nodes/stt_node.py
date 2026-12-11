# -*- coding: utf-8 -*-
"""
nodes/stt_node.py -- ROS 2 node wrapping the speech-to-text engine.

Enables the microphone only when requested on /stt/listen (and never while
tts_node is actively speaking), transcribes visitor speech via core.stt_engine,
and publishes the recognised text on /stt_result.

Subscriptions
    /stt/listen             std_msgs/Bool     (True = listen for one command)
    /tts_status             std_msgs/String   ("speaking" / "idle")

Publications
    /stt_result             std_msgs/String   (transcribed utterance)
    /stt/status             std_msgs/String   ("idle" / "listening" / "unavailable")
"""

import os
import sys
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import STT_LISTEN_TIMEOUT, STT_PHRASE_LIMIT
from core.stt_engine import STTEngine
from nodes import run_node


class STTNode(Node):
    """ROS 2 wrapper around STTEngine with echo-safe TTS gating."""

    def __init__(self) -> None:
        super().__init__("stt_node")
        self.get_logger().info("STTNode starting ...")

        self._engine = STTEngine()
        self._tts_speaking: bool = False
        self._listening: bool = False
        self._lock = threading.Lock()
        self._shutdown = threading.Event()
        self._worker: threading.Thread | None = None

        self._pub_result = self.create_publisher(String, "/stt_result", 10)
        self._pub_status = self.create_publisher(String, "/stt/status", 10)

        self.create_subscription(Bool, "/stt/listen", self._listen_cb, 10)
        self.create_subscription(String, "/tts_status", self._tts_status_cb, 10)

        if not self._engine.is_available():
            self.get_logger().warning(
                "STT microphone backend unavailable — waiting for external /stt_result or manual input."
            )
            self._publish_status("unavailable")
        else:
            self._publish_status("idle")

        self.get_logger().info("STTNode ready — listening for /stt/listen triggers.")

    def _tts_status_cb(self, msg: String) -> None:
        self._tts_speaking = msg.data.strip().lower() == "speaking"

    def _listen_cb(self, msg: Bool) -> None:
        if not msg.data:
            return
        if self._tts_speaking:
            self.get_logger().info("TTS is speaking — deferring microphone capture.")
            return
        if not self._engine.is_available():
            self._publish_status("unavailable")
            return

        with self._lock:
            if self._listening:
                return
            self._listening = True
            self._worker = threading.Thread(
                target=self._listen_once, daemon=True, name="stt_worker"
            )
            self._worker.start()

    def _listen_once(self) -> None:
        try:
            if not self._shutdown.is_set() and rclpy.ok():
                self._publish_status("listening")
            text = self._engine.listen(
                timeout=STT_LISTEN_TIMEOUT,
                phrase_time_limit=STT_PHRASE_LIMIT,
            )
            if text and not self._shutdown.is_set() and rclpy.ok():
                self.get_logger().info(f"STT heard: '{text}'")
                out = String()
                out.data = text
                self._pub_result.publish(out)
        finally:
            with self._lock:
                self._listening = False
            if not self._shutdown.is_set() and rclpy.ok():
                self._publish_status("idle" if self._engine.is_available() else "unavailable")

    def _publish_status(self, status: str) -> None:
        msg = String()
        msg.data = status
        self._pub_status.publish(msg)

    def destroy_node(self) -> None:
        self._shutdown.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        super().destroy_node()


def main(args=None) -> None:
    """Spin the STTNode until shutdown."""
    run_node(STTNode, args=args)


if __name__ == "__main__":
    main()
