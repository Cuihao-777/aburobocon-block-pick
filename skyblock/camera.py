"""RGB-D 采集层：RealSense 实时流 / 离线数据集回放。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .geometry import Frame


class BaseSource:
    """采集源接口。"""

    def read(self) -> Frame | None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def frames(self, max_frames: int | None = None) -> Iterator[Frame]:
        count = 0
        while max_frames is None or count < max_frames:
            frame = self.read()
            if frame is None:
                break
            yield frame
            count += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RealSenseSource(BaseSource):
    """RealSense（D435/D455 等）实时 RGB-D，深度已对齐到彩色。"""

    def __init__(self, cfg):
        import pyrealsense2 as rs  # 延迟导入，离线环境不必安装

        self._rs = rs
        self._cfg = cfg
        self._pipeline = rs.pipeline()
        stream_cfg = rs.config()
        w, h, fps = int(cfg.width), int(cfg.height), int(cfg.fps)
        stream_cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        stream_cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)

        self._profile = self._pipeline.start(stream_cfg)
        self._align = rs.align(rs.stream.color) if cfg.align_to_color else None

        sensor = self._profile.get_device().first_depth_sensor()
        self._depth_scale = float(sensor.get_depth_scale())

        self._hole = None
        if bool(getattr(cfg, "hole_filling", False)):
            self._hole = rs.hole_filling_filter()

        intr = self._profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0.0, intr.ppx],
                           [0.0, intr.fy, intr.ppy],
                           [0.0, 0.0, 1.0]], dtype=np.float64)

        # 丢弃预热帧，等自动曝光稳定
        for _ in range(8):
            self._pipeline.wait_for_frames()

    def read(self) -> Frame | None:
        rs = self._rs
        frames = self._pipeline.wait_for_frames()
        if self._align is not None:
            frames = self._align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None
        if self._hole is not None:
            depth_frame = self._hole.process(depth_frame)

        color = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth = depth_raw.astype(np.float32) * self._depth_scale
        return Frame(color=color, depth=depth, K=self.K, stamp=float(color_frame.get_timestamp()))

    def close(self) -> None:
        try:
            self._pipeline.stop()
        except Exception:  # pragma: no cover
            pass


class FolderSource(BaseSource):
    """离线数据集：rgb.png / depth.png(或 depth.npy) / intrinsics.json。"""

    def __init__(self, data_dir: str | Path, depth_scale: float = 0.001):
        self.dir = Path(data_dir)
        if not self.dir.is_dir():
            raise FileNotFoundError(f"数据目录不存在: {self.dir}")
        self.depth_scale = depth_scale
        self.K = self._load_intrinsics()
        self._read_once = False

    def _load_intrinsics(self) -> np.ndarray:
        path = self.dir / "intrinsics.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "K" in data:
                return np.array(data["K"], dtype=np.float64)
            if isinstance(data, dict) and "fx" in data:
                return np.array([[data["fx"], 0.0, data["cx"]],
                                 [0.0, data["fy"], data["cy"]],
                                 [0.0, 0.0, 1.0]], dtype=np.float64)
            if isinstance(data, list):
                return np.array(data, dtype=np.float64)
        # 兜底：按 640x480 / 69° HFOV 估计
        color_path = self.dir / "rgb.png"
        if color_path.exists():
            img = cv2.imread(str(color_path))
            h, w = img.shape[:2]
            fx = 0.5 * w / np.tan(np.radians(69.0) / 2.0)
            return np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]])
        raise FileNotFoundError(f"{self.dir} 缺少 intrinsics.json 与 rgb.png")

    def read(self) -> Frame | None:
        if self._read_once:
            return None
        color = cv2.imread(str(self.dir / "rgb.png"), cv2.IMREAD_COLOR)
        if color is None:
            raise FileNotFoundError(f"无法读取 {self.dir / 'rgb.png'}")

        npy = self.dir / "depth.npy"
        if npy.exists():
            depth = np.load(npy).astype(np.float32)
        else:
            raw = cv2.imread(str(self.dir / "depth.png"), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise FileNotFoundError(f"无法读取 {self.dir / 'depth.png'}")
            depth = raw.astype(np.float32) * self.depth_scale
        if depth.shape[:2] != color.shape[:2]:
            raise ValueError(f"深度({depth.shape[:2]})与彩色({color.shape[:2]})尺寸不一致")
        self._read_once = True
        return Frame(color=color, depth=depth, K=self.K)


def make_source(cfg) -> BaseSource:
    backend = str(cfg.camera.backend).lower()
    if backend == "realsense":
        return RealSenseSource(cfg.camera)
    if backend == "folder":
        return FolderSource(cfg.camera.data_dir)
    raise ValueError(f"未知的相机后端: {backend}")
