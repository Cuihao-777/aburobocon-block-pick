"""在 RGB 图像中提取天块可见轮廓，生成最小面积旋转外接矩形与四角点。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import order_corners


@dataclass
class BlockBox:
    quad: np.ndarray        # (4, 2) 有序角点：tl, tr, br, bl
    rect: tuple             # cv2.minAreaRect 原始结果
    area_px: float
    mask: np.ndarray        # 最终使用的像素掩膜
    outline: np.ndarray     # 轮廓点 (M, 2)
    used_components: int

    @property
    def corners_xy(self) -> list[list[int]]:
        return [[int(round(x)), int(round(y))] for x, y in self.quad]


def extract_block_contour(color: np.ndarray, us: np.ndarray, vs: np.ndarray,
                          color_mask: np.ndarray, cfg) -> BlockBox | None:
    """以聚类像素为种子，取回同一物块的完整彩色轮廓，再拟合最小外接旋转矩形。"""
    h, w = color_mask.shape
    if us.size == 0:
        return None

    seed = np.zeros((h, w), np.uint8)
    seed[vs, us] = 255
    seed = _close(seed, 7)
    seed = _fill_holes(seed)

    # 只接受与该物块空间连通的同色像素，避免把旁边别的块吞进来
    reach = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    region = cv2.bitwise_and(color_mask, color_mask, mask=(reach > 0).astype(np.uint8))
    region = _close(region, 5)
    region = _open(region, 3)

    region = _keep_major_components(region, ratio=0.12)
    if not np.any(region):
        region = seed

    union = cv2.bitwise_or(region, seed)
    pts = _component_outline_points(union)
    if pts.shape[0] < 20:
        return None

    rect = cv2.minAreaRect(np.ascontiguousarray(pts, dtype=np.float32))
    quad = order_corners(cv2.boxPoints(rect))
    return BlockBox(quad=quad, rect=rect, area_px=float(rect[1][0] * rect[1][1]),
                  mask=union, outline=pts, used_components=_count_components(union))


def _component_outline_points(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.empty((0, 2), np.float32)
    pts = np.concatenate([c.reshape(-1, 2) for c in contours if c.shape[0] >= 3], axis=0)
    return pts.astype(np.float32)


def _keep_major_components(mask: np.ndarray, ratio: float) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    threshold = max(1, int(areas.max() * ratio))
    out = np.zeros_like(mask)
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] >= threshold:
            out[labels == idx] = 255
    return out


def _count_components(mask: np.ndarray) -> int:
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return int(sum(1 for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] > 20))


def _open(mask: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _close(mask: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    flood = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, holes)
