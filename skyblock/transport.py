"""抓取目标下发后端：stdout / JSONL 文件 / TCP / ROS 2。"""
from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any


class BaseSender:
    name = "base"

    def send(self, payload: dict[str, Any]) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class StdoutSender(BaseSender):
    name = "stdout"

    def send(self, payload: dict[str, Any]) -> bool:
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        return True


class FileSender(BaseSender):
    name = "file"

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def send(self, payload: dict[str, Any]) -> bool:
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return True


class TcpSender(BaseSender):
    """每行一个 JSON，便于下位机用 C++/Python 简单解析。"""

    name = "tcp"

    def __init__(self, host: str, port: int, timeout: float = 2.0):
        self.host, self.port, self.timeout = host, int(port), float(timeout)
        self._sock: socket.socket | None = None

    def _connect(self) -> bool:
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            return True
        except OSError as exc:
            print(f"[tcp] 连接 {self.host}:{self.port} 失败: {exc}")
            self._sock = None
            return False

    def send(self, payload: dict[str, Any]) -> bool:
        line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        for attempt in range(2):
            if self._sock is None and not self._connect():
                return False
            try:
                self._sock.sendall(line)
                return True
            except OSError:
                self._sock = None
                if attempt == 1:
                    return False
        return False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


class Ros2Sender(BaseSender):
    """发布 std_msgs/String(JSON)，避免引入自定义消息包的编译依赖。"""

    name = "ros2"

    def __init__(self, topic: str, node_name: str = "skyblock_sender"):
        import rclpy
        from std_msgs.msg import String

        self._rclpy = rclpy
        self._String = String
        if not rclpy.ok():
            rclpy.init(args=None)
        self._node = rclpy.create_node(node_name)
        self._pub = self._node.create_publisher(String, topic, 10)
        self.topic = topic

    def send(self, payload: dict[str, Any]) -> bool:
        msg = self._String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._pub.publish(msg)
        return True

    def close(self) -> None:
        try:
            self._node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:  # pragma: no cover
            pass


def make_sender(cfg) -> BaseSender:
    backend = str(cfg.send.backend).lower()
    if backend == "stdout":
        return StdoutSender()
    if backend == "file":
        return FileSender(str(cfg.send.file_path))
    if backend == "tcp":
        return TcpSender(str(cfg.send.tcp_host), int(cfg.send.tcp_port))
    if backend == "ros2":
        return Ros2Sender(str(cfg.send.ros2_topic))
    raise ValueError(f"未知的下发后端: {backend}")
