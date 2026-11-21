"""端到端流程：RGB-D → 候选物块 → 点云 → 分块 → 测面 → 判定 → 外接矩形四角点。"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import candidate as cand
from .contour import BlockBox, extract_block_contour
from .geometry import Frame, backproject
from .planes import (BoundaryReport, PlaneFace, check_boundary, cluster_points,
                     find_stacked_split, fit_visible_faces)
from .rules import EARTH, SKY, UNKNOWN, Decision, decide, is_dual_color


@dataclass
class Block:
    index: int
    us: np.ndarray
    vs: np.ndarray
    points: np.ndarray
    faces: list[PlaneFace]
    edge_est: float
    edge_std: float
    consistency: float
    composition: dict[str, float]
    dual_color: bool
    boundary: BoundaryReport
    decision: Decision
    skybox: BlockBox | None = None

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def centroid(self) -> np.ndarray:
        return self.points.mean(axis=0)


@dataclass
class PipelineResult:
    frame: Frame
    masks: cand.ColorMasks
    cloud: cand.CandidateCloud
    blocks: list[Block]
    sky: Block | None = None
    notes: list[str] = field(default_factory=list)


def run(frame: Frame, cfg) -> PipelineResult:
    """执行完整识别流程。"""
    masks = cand.build_color_masks(frame.color, cfg.color)
    cloud = cand.build_candidate_cloud(frame, masks, cfg)
    notes: list[str] = []

    if len(cloud) == 0:
        notes.append("候选点云为空：检查颜色阈值 / 深度范围 / 相机对齐")
        return PipelineResult(frame, masks, cloud, [], None, notes)

    clusters = cluster_points(cloud.points, float(cfg.cluster.eps_m),
                              int(cfg.cluster.min_points),
                              int(cfg.cluster.max_clusters),
                              float(getattr(cfg.cluster, "voxel_m", 0.0)))
    notes.append(f"候选点 {len(cloud)} 个，聚类出 {len(clusters)} 个物块")
    if not clusters:
        notes.append("聚类为空：可适当增大 cluster.eps_m 或降低 min_points")

    blocks: list[Block] = []
    for sel in clusters:
        _process_cluster(sel, 0, cloud, frame, cfg, notes, blocks)

    # 每个物块都提取轮廓，天块与地块都要给出外接矩形四角点
    for block in blocks:
        block.skybox = extract_block_contour(frame.color, block.us, block.vs,
                                            masks.candidate, cfg.color)
        if block.skybox is None:
            notes.append(f"物块 #{block.index} 轮廓提取失败")

    sky = _pick_sky(blocks, cfg)
    return PipelineResult(frame, masks, cloud, blocks, sky, notes)


def _process_cluster(sel: np.ndarray, level: int, cloud: cand.CandidateCloud,
                     frame: Frame, cfg, notes: list[str],
                     blocks: list[Block]) -> None:
    """处理一个聚类；若检测到上下叠放，先按高度拆成两层再分别处理。"""
    pts = cloud.points[sel]
    us, vs = cloud.us[sel], cloud.vs[sel]
    faces = fit_visible_faces(pts, frame.K, cfg.plane, cfg.measure)

    max_level = int(getattr(cfg.cluster, "max_split_depth", 1))
    min_pts = int(cfg.cluster.min_points)
    if level < max_level:
        split = find_stacked_split(
            faces,
            float(getattr(cfg.cluster, "stacked_normal_dot", 0.95)),
            float(getattr(cfg.cluster, "stacked_gap_m", 0.06)))
        if split is not None:
            upper, lower, gap = split
            h_cut = float(lower.center_3d @ upper.normal) + 0.02
            h = pts @ upper.normal
            up_mask = h > h_cut
            if int(up_mask.sum()) >= min_pts and int((~up_mask).sum()) >= min_pts:
                notes.append(f"检测到叠放(层间 {gap * 100:.1f}cm)，已拆成两层分别测量")
                _process_cluster(sel[up_mask], level + 1, cloud, frame, cfg, notes, blocks)
                _process_cluster(sel[~up_mask], level + 1, cloud, frame, cfg, notes, blocks)
                return

    boundary = check_boundary(us, vs, frame.depth, frame.K, faces,
                              cfg.boundary, cfg.measure)
    edge_est, edge_std, consistency = _fuse_edges(faces, pts)
    comp = cand.color_composition(cloud.cls[sel])
    dual = is_dual_color(comp, float(cfg.color.dual_color_min_ratio))
    decision = decide(edge_est, edge_std, boundary.complete, dual, cfg.rules)

    blocks.append(Block(index=len(blocks), us=us, vs=vs, points=pts, faces=faces,
                        edge_est=edge_est, edge_std=edge_std,
                        consistency=consistency, composition=comp,
                        dual_color=dual, boundary=boundary, decision=decision))


def _fuse_edges(faces: list[PlaneFace], points: np.ndarray) -> tuple[float, float, float]:
    """多可见面加权融合；无面时退化为点云包围盒短边的保守估计。"""
    if not faces:
        extent = np.linalg.norm(points.max(axis=0) - points.min(axis=0))
        return float(extent / np.sqrt(3)), float(extent * 0.1), 0.0

    edges = np.array([f.edge_est for f in faces], dtype=np.float64)
    stds = np.array([f.edge_std for f in faces], dtype=np.float64)
    weights = np.array([float(f.indices.size) for f in faces], dtype=np.float64)
    weights /= weights.sum()

    est = float((edges * weights).sum())
    within = float(np.sqrt((stds ** 2 * weights ** 2).sum()))
    between = float(np.sqrt(((edges - est) ** 2 * weights).sum()))
    std = float(np.sqrt(within ** 2 + between ** 2))
    consistency = float(max(0.0, 1.0 - between / max(est, 1e-6)))
    return est, std, consistency


def _pick_sky(blocks: list[Block], cfg) -> Block | None:
    """优先选判定为天块且置信度最高的物块。"""
    skies = [b for b in blocks if b.decision.label == SKY]
    if not skies:
        return None
    skies.sort(key=lambda b: (b.decision.confidence, b.consistency, b.n_points), reverse=True)
    return skies[0]


def to_payload(result: PipelineResult) -> dict:
    """序列化为可直接喂给上层决策/下位机的 JSON。"""
    frame = result.frame
    h, w = frame.depth.shape
    sky = result.sky
    payload: dict = {
        "image_size": [int(w), int(h)],
        "stamp": float(frame.stamp),
        "sky_detected": sky is not None,
        "candidates": [],
    }
    for block in result.blocks:
        payload["candidates"].append(_block_payload(block))

    if sky is not None:
        payload["sky"] = _block_payload(sky)
        payload["corners_px"] = sky.skybox.corners_xy if sky.skybox else None
        payload["corners_order"] = ["tl", "tr", "br", "bl"]
        if sky.skybox is not None:
            (cx, cy), (rw, rh), ang = sky.skybox.rect
            payload["rect_px"] = {"center": [float(cx), float(cy)],
                                  "size": [float(rw), float(rh)],
                                  "angle_deg": float(ang)}
        payload["notes"] = result.notes
    return payload


def _block_payload(block: Block) -> dict:
    payload = {
        "index": block.index,
        "label": block.decision.label,
        "confidence": round(float(block.decision.confidence), 4),
        "edge_m": round(float(block.edge_est), 4),
        "edge_cm": round(float(block.edge_est) * 100.0, 2),
        "edge_std_cm": round(float(block.edge_std) * 100.0, 2),
        "edge_interval_cm": [round(v * 100, 2) for v in block.decision.interval],
        "n_points": block.n_points,
        "centroid_m": [round(float(v), 4) for v in block.centroid],
        "faces_visible": len(block.faces),
        "face_sizes_cm": [[round(f.size_u * 100, 2), round(f.size_v * 100, 2)] for f in block.faces],
        "face_fill": [round(float(f.fill_ratio), 3) for f in block.faces],
        "consistency": round(float(block.consistency), 3),
        "dual_color": bool(block.dual_color),
        "color_ratio": {k: round(float(v), 3) for k, v in block.composition.items()},
        "boundary": {
            "complete": bool(block.boundary.complete),
            "truncated": bool(block.boundary.truncated),
            "occluded": bool(block.boundary.occluded),
            "edge_gap_px": int(block.boundary.edge_gap_px),
            "occlusion_ratio": round(float(block.boundary.occlusion_ratio), 4),
        },
        "reasons": block.decision.reasons,
    }
    if block.skybox is not None:
        payload["corners_px"] = block.skybox.corners_xy
    return payload


# ------------------------------------------------------------------ 绘制

PALETTE = {SKY: (0, 255, 0), EARTH: (0, 165, 255), UNKNOWN: (150, 150, 150)}


def annotate(result: PipelineResult, cfg) -> np.ndarray:
    """在 RGB 上绘制每个物块的外接矩形；天块额外标出四角点编号。"""
    image = result.frame.color.copy()
    if not bool(cfg.output.draw_labels):
        return image

    for block in result.blocks:
        color = PALETTE.get(block.decision.label, (200, 200, 200))
        for face in block.faces:
            u, v = backproject(face.corner_3d, result.frame.K)
            poly = np.stack([u, v], axis=1).astype(np.int32)
            cv2.polylines(image, [poly], True, _fade(color), 1, cv2.LINE_AA)

        box = block.skybox
        if box is not None:
            quad = box.quad.astype(np.int32)
            thick = 2 if block.decision.label != UNKNOWN else 1
            cv2.polylines(image, [quad], True, color, thick, cv2.LINE_AA)
            if block is result.sky:
                _draw_corners(image, box.quad)
            _draw_label(image, box.quad, color,
                        f"{block.decision.label.upper()} {block.edge_est * 100:.1f}cm "
                        f"conf={block.decision.confidence:.2f}")
        else:
            cx, cy = int(np.mean(block.us)), int(np.mean(block.vs))
            cv2.putText(image, block.decision.label.upper(), (cx - 24, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return image


def _fade(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(int(c * 0.55 + 90) for c in color)


def _draw_corners(image: np.ndarray, quad: np.ndarray) -> None:
    center = quad.mean(axis=0)
    for i, (x, y) in enumerate(quad):
        cv2.circle(image, (int(x), int(y)), 4, (0, 0, 255), -1, cv2.LINE_AA)
        d = np.array([x, y]) - center
        d = d / (np.linalg.norm(d) + 1e-6) * 16.0
        cv2.putText(image, str(i), (int(x + d[0]) - 3, int(y + d[1]) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)


def _draw_label(image: np.ndarray, quad: np.ndarray, color: tuple[int, int, int],
                text: str) -> None:
    tx = int(quad[:, 0].min())
    ty = int(quad[:, 1].min()) - 10
    if ty < 16:
        ty = int(quad[:, 1].max()) + 20
    cv2.putText(image, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def debug_mosaic(result: PipelineResult) -> np.ndarray:
    """调试视图：左=候选掩膜, 中=聚类着色, 右=标注结果。"""
    masks = result.masks
    vis = np.zeros_like(result.frame.color)
    vis[masks.red > 0] = (0, 0, 220)
    vis[masks.blue > 0] = (220, 80, 0)

    colored = np.zeros_like(result.frame.color)
    rng = np.random.default_rng(7)
    for block in result.blocks:
        color = rng.integers(60, 255, size=3).tolist()
        colored[block.vs, block.us] = color

    return np.hstack([vis, colored, result.frame.color])
