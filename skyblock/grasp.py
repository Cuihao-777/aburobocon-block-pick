"""抓取位姿估计：顶面中心 + 主轴 → 抓取点/TCP 姿态，并变换到机器人基座系。

只依赖可见面几何，不需要预先知道相机姿态：
"最面向相机的那个面"就是桌面上的顶面（俯视工位）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .pipeline import Block, PipelineResult
from .rules import EARTH, SKY, UNKNOWN


@dataclass
class GraspTarget:
    label: str
    edge_m: float
    confidence: float
    width_m: float

    top_center_cam: np.ndarray
    grasp_point_cam: np.ndarray
    up_cam: np.ndarray
    yaw_cam_deg: float

    position: np.ndarray            # 基座系预抓取点
    grasp_position: np.ndarray      # 基座系闭合位置（顶面中心）
    quaternion: np.ndarray          # xyzw，工具 z 轴朝下
    yaw_deg: float                  # 基座水平面内 yaw，mod 90
    feasible: bool
    pose_source: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self, frame_id: str) -> dict:
        return {
            "label": self.label,
            "edge_cm": round(self.edge_m * 100, 2),
            "width_cm": round(self.width_m * 100, 2),
            "confidence": round(self.confidence, 3),
            "position": [round(float(v), 4) for v in self.position],
            "grasp_position": [round(float(v), 4) for v in self.grasp_position],
            "quaternion": [round(float(v), 4) for v in self.quaternion],
            "yaw_deg": round(float(self.yaw_deg), 2),
            "feasible": bool(self.feasible),
            "pose_source": self.pose_source,
            "frame_id": frame_id,
            "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------- 外参

def load_extrinsic(cfg) -> tuple[np.ndarray, str]:
    """读取 T_base_cam（4x4）。缺省时认为基座系 == 相机系。"""
    path = getattr(cfg.robot, "T_base_cam_path", None)
    if path:
        p = Path(path)
        if p.suffix == ".npy":
            T = np.load(p).astype(np.float64)
        else:
            T = np.array(json.loads(p.read_text(encoding="utf-8")), dtype=np.float64)
        return _normalize_T(T), "file"
    raw = getattr(cfg.robot, "T_base_cam", None)
    if raw:
        return _normalize_T(np.array(raw, dtype=np.float64)), "config"
    return np.eye(4), "identity"


def _normalize_T(T: np.ndarray) -> np.ndarray:
    if T.shape != (4, 4):
        raise ValueError(f"外参必须是 4x4，收到 {T.shape}")
    return T


# ---------------------------------------------------------------- 顶面

def resolve_up_cam(cfg, R_bc: np.ndarray, has_extrinsic: bool) -> np.ndarray | None:
    """求"世界向上"在相机系下的方向；拿不到就返回 None，改用图像判据。"""
    explicit = getattr(cfg.robot, "up_cam", None)
    if explicit is not None:
        v = np.array(explicit, dtype=np.float64)
        return v / (np.linalg.norm(v) + 1e-12)
    if has_extrinsic:
        up_base = np.array(getattr(cfg.robot, "up_in_base", [0.0, 0.0, 1.0]), dtype=np.float64)
        v = R_bc.T @ up_base
        return v / (np.linalg.norm(v) + 1e-12)
    return None


def _select_top_face(block: Block, min_facing: float,
                     up_cam: np.ndarray | None,
                     min_area_ratio: float = 0.35) -> tuple[object | None, float]:
    """选出顶面。

    俯角接近 45° 时顶面与正面的法向几乎同向，单靠"最面向相机"会选错，
    所以优先用重力方向（n 与 up 最同向者），其次用"顶面在图像中更靠上"。
    """
    cands = [f for f in block.faces if float(-f.normal[2]) >= min_facing]
    if not cands:
        return None, 0.0

    # 小碎片面(遮挡边缘残余)会把位姿拽偏：先按面积筛掉，再要求矩形接近正方形
    max_area = max(f.area for f in cands)
    cands = [f for f in cands if f.area >= min_area_ratio * max_area]
    square_like = [f for f in cands if f.wh_ratio >= 0.75]
    if square_like:
        cands = square_like
    if not cands:
        return None, 0.0

    if up_cam is not None:
        scored = [(float(f.normal @ up_cam), f) for f in cands]
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1], scored[0][0]

    def v_center(face) -> float:
        return float(np.median(block.vs[face.indices])) if face.indices.size else 1e9

    top = min(cands, key=v_center)
    # 用"与相机夹角"作为置信度参考：越正对相机越可信
    return top, float(-top.normal[2])


def _quat_from_rot(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 → 四元数 (x, y, z, w)。"""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q = q / (np.linalg.norm(q) + 1e-12)
    return -q if q[3] < 0 else q  # 统一到 w>=0 的最短旋转表示


# ---------------------------------------------------------------- 目标生成

def build_targets(result: PipelineResult, cfg) -> list[GraspTarget]:
    """为每个物块生成抓取目标，按 priority 排序。"""
    T_base_cam, extrinsic_source = load_extrinsic(cfg)
    R_bc, t_bc = T_base_cam[:3, :3], T_base_cam[:3, 3]
    up_cam = resolve_up_cam(cfg, R_bc, extrinsic_source != "identity")

    targets: list[GraspTarget] = []
    for block in result.blocks:
        if block.decision.label == UNKNOWN and not bool(getattr(cfg.grasp, "include_unknown", False)):
            continue
        if block.decision.confidence < float(cfg.grasp.min_confidence):
            continue
        target = _build_one(block, R_bc, t_bc, cfg, extrinsic_source, up_cam)
        if target is not None:
            targets.append(target)

    targets.sort(key=lambda t: _priority_key(t, cfg))
    return targets


def _priority_key(target: GraspTarget, cfg) -> tuple[int, float]:
    order = list(getattr(cfg.grasp, "priority", [SKY, EARTH]))
    rank = order.index(target.label) if target.label in order else len(order)
    return rank, -target.confidence


def _build_one(block: Block, R_bc: np.ndarray, t_bc: np.ndarray, cfg,
               extrinsic_source: str, up_hint: np.ndarray | None) -> GraspTarget | None:
    reasons: list[str] = []
    edge = float(block.edge_est)
    top, facing = _select_top_face(
        block, float(getattr(cfg.grasp, "min_top_facing", 0.35)), up_hint,
        float(getattr(cfg.grasp, "top_face_min_area_ratio", 0.35)))

    if top is None:
        reasons.append("无正对相机的顶面，无法确定抓取位姿")
        return GraspTarget(
            label=block.decision.label, edge_m=edge, confidence=0.0,
            width_m=edge, top_center_cam=block.centroid, grasp_point_cam=block.centroid,
            up_cam=np.array([0.0, -1.0, 0.0]), yaw_cam_deg=0.0,
            position=block.centroid @ R_bc.T + t_bc,
            grasp_position=block.centroid @ R_bc.T + t_bc,
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]), yaw_deg=0.0,
            feasible=False, pose_source="none", reasons=reasons)

    # 顶面外法向指向物体上方（也指向相机），即"世界向上"在相机系的方向
    up_cam = top.normal / (np.linalg.norm(top.normal) + 1e-12)
    top_center = top.center_3d
    axis = top.axis_u_3d

    # 工具 z 轴朝下（-up），x 轴沿顶面主轴
    tool_z = -up_cam
    tool_x = axis - float(axis @ tool_z) * tool_z
    n = np.linalg.norm(tool_x)
    if n < 1e-6:
        tool_x = top.axis_v_3d - float(top.axis_v_3d @ tool_z) * tool_z
        n = np.linalg.norm(tool_x)
    tool_x = tool_x / (n + 1e-12)
    tool_y = np.cross(tool_z, tool_x)
    R_cam_tool = np.stack([tool_x, tool_y, tool_z], axis=1)

    clearance = float(cfg.grasp.approach_clearance_m)
    grasp_point_cam = top_center + clearance * up_cam

    R_base_tool = R_bc @ R_cam_tool
    quat = _quat_from_rot(R_base_tool)

    position = top_center @ R_bc.T + t_bc + clearance * (up_cam @ R_bc.T)

    # 平行夹爪夹在立方体两侧 → 闭合点取立方体中心；吸盘 → 取顶面中心
    tool_type = str(getattr(cfg.grasp, "tool_type", "gripper"))
    depth_offset = edge / 2.0 if tool_type == "gripper" else 0.0
    close_point_cam = top_center - depth_offset * up_cam
    grasp_position = close_point_cam @ R_bc.T + t_bc

    up_base = R_bc @ up_cam
    x_base = R_bc @ tool_x
    x_base = x_base - float(x_base @ up_base) * up_base
    yaw = float(np.degrees(np.arctan2(x_base[1], x_base[0])))
    yaw_mode = str(getattr(cfg.grasp, "yaw_mode", "mod90"))
    yaw = yaw % 90.0 if yaw_mode == "mod90" else yaw % 360.0

    width = edge + float(cfg.grasp.gripper_margin_m)
    max_width = float(cfg.grasp.gripper_max_width_m)
    feasible = width <= max_width
    if not feasible:
        reasons.append(f"夹爪开口 {width * 100:.1f}cm 超过上限 {max_width * 100:.0f}cm")
    if facing < 0.5:
        reasons.append(f"顶面较倾斜(facing={facing:.2f})，中心估计精度下降")
    if block.decision.label == UNKNOWN:
        reasons.append("尺寸未通过规则校验，仅建议抓取")
    if extrinsic_source == "identity":
        reasons.append("未配置 T_base_cam，坐标仍在相机系")

    return GraspTarget(
        label=block.decision.label, edge_m=edge,
        confidence=float(block.decision.confidence), width_m=width,
        top_center_cam=top_center, grasp_point_cam=grasp_point_cam,
        up_cam=up_cam, yaw_cam_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))),
        position=position, grasp_position=grasp_position,
        quaternion=quat, yaw_deg=yaw, feasible=feasible,
        pose_source="top_face", reasons=reasons)


def build_message(result: PipelineResult, targets: list[GraspTarget], frame_id: str) -> dict:
    """组装下发给机械臂的完整消息。"""
    h, w = result.frame.depth.shape
    blocks = []
    for block in result.blocks:
        entry = {
            "label": block.decision.label,
            "edge_cm": round(float(block.edge_est) * 100, 2),
            "confidence": round(float(block.decision.confidence), 3),
            "complete": bool(block.boundary.complete),
        }
        if block.skybox is not None:
            entry["corners_px"] = block.skybox.corners_xy
        blocks.append(entry)

    return {
        "stamp": float(result.frame.stamp),
        "frame_id": frame_id,
        "image_size": [int(w), int(h)],
        "targets": [t.to_dict(frame_id) for t in targets],
        "scene": {
            "sky_detected": result.sky is not None,
            "earth_detected": any(b.decision.label == EARTH for b in result.blocks),
            "blocks": blocks,
        },
    }


# ---------------------------------------------------------------- 目标确认

@dataclass
class _Track:
    label: str
    position: np.ndarray
    hits: int = 1
    sent: bool = False


class TargetConfirmer:
    """连续 N 帧命中同一位置才认定目标，防止抖动误发。"""

    def __init__(self, confirm_frames: int = 3, position_tol_m: float = 0.06,
                 repeat: bool = False):
        self.confirm_frames = max(1, int(confirm_frames))
        self.position_tol_m = float(position_tol_m)
        self.repeat = bool(repeat)
        self._tracks: list[_Track] = []

    def update(self, targets: list[GraspTarget]) -> list[GraspTarget]:
        ready: list[GraspTarget] = []
        matched: set[int] = set()

        for target in targets:
            track = self._match(target, matched)
            if track is None:
                track = _Track(label=target.label, position=target.position.copy())
                self._tracks.append(track)
            else:
                track.hits += 1
                track.position = target.position.copy()
            matched.add(id(track))

            if track.sent and not self.repeat:
                continue
            if track.hits >= self.confirm_frames:
                track.sent = True
                ready.append(target)

        # 连续多帧未命中的轨迹直接丢弃，避免旧目标占位
        self._tracks = [t for t in self._tracks if id(t) in matched]

        # 同一类别按 priority 顺序输出
        return ready

    def _match(self, target: GraspTarget, matched: set[int]) -> _Track | None:
        best, best_d = None, self.position_tol_m
        for track in self._tracks:
            if id(track) in matched or track.label != target.label:
                continue
            d = float(np.linalg.norm(track.position - target.position))
            if d < best_d:
                best, best_d = track, d
        return best

    def reset(self) -> None:
        self._tracks.clear()
