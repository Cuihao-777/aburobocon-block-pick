"""合成一份带真值的 RGB-D 场景，用于无相机环境下验证整条链路。

用法:
    python3 tools/simulate_scene.py --out datasets/synthetic --yaw 18 --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

RED = np.array([40, 40, 205], dtype=np.float32)
BLUE = np.array([185, 75, 40], dtype=np.float32)
TABLE = np.array([205, 205, 200], dtype=np.float32)


def look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.stack([right, down, forward])  # 世界 -> 相机 旋转


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def intersect_obb(origin: np.ndarray, dirs: np.ndarray, center: np.ndarray,
                  half: np.ndarray, yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """射线与 OBB 求交，返回 (t, 局部命中面法向, 局部命中点)。dirs 为非归一化射线(z_c=1)。"""
    rot = rot_z(yaw)
    o_local = (origin - center) @ rot        # 等价于 rot.T @ (o-c)
    d_local = dirs @ rot
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d_local
        t1 = (-half - o_local) * inv
        t2 = (half - o_local) * inv
    tmin = np.max(np.minimum(t1, t2), axis=-1)
    tmax = np.min(np.maximum(t1, t2), axis=-1)
    hit = (tmax > np.maximum(tmin, 0.0)) & (tmin > 0.0)
    t = np.where(hit, tmin, np.inf)

    # 命中面：tmin 对应的轴
    tnear = np.minimum(t1, t2)
    axis = np.argmax(tnear, axis=-1)
    sign = np.take_along_axis(d_local, axis[..., None], axis=-1)[..., 0] > 0
    normal_local = np.zeros((*axis.shape, 3), dtype=np.float64)
    np.put_along_axis(normal_local, axis[..., None], np.where(sign, -1.0, 1.0)[..., None], axis=-1)

    hit_local = o_local + t[..., None] * d_local
    return t, normal_local, hit_local


def build_scene(seed: int = 0, case: str = "pair") -> dict:
    rng = np.random.default_rng(seed)
    blocks = [
        {   # 天块 20cm：上下双色拼块
            "name": "sky_20cm",
            "kind": "sky",
            "center": np.array([-0.22, 0.12, 0.10]),
            "size": 0.20,
            "yaw": float(rng.uniform(-25, 25)),
            "primary": "blue" if seed % 2 == 0 else "red",
        },
    ]
    if case in ("pair", "earth-only"):
        blocks.append({   # 地块 35cm：纯色立方体，用于验证"排除地块解释"
            "name": "earth_35cm",
            "kind": "earth",
            "center": np.array([0.30, 0.00, 0.175]),
            "size": 0.35,
            "yaw": float(rng.uniform(-15, 15)),
            "earth_color": "red" if seed % 2 == 0 else "blue",
        })
    if case == "earth-only":
        blocks = blocks[1:]
    if case == "sky-partial":
        blocks.append({   # 灰柱遮挡天块，用于验证"遮挡 vs 真实边缘"
            "name": "occluder",
            "kind": "occluder",
            "center": np.array([-0.30, -0.16, 0.16]),
            "size": 0.16,
            "yaw": 0.0,
        })
    if case == "stacked":
        blocks = [
            {   # 地块 35cm 在下面
                "name": "earth_35cm",
                "kind": "earth",
                "center": np.array([0.28, 0.02, 0.175]),
                "size": 0.35,
                "yaw": float(rng.uniform(-12, 12)),
                "earth_color": "red" if seed % 2 == 0 else "blue",
            },
            {   # 天块 20cm 叠在地块上
                "name": "sky_20cm",
                "kind": "sky",
                "center": np.array([0.28, 0.02, 0.45]),
                "size": 0.20,
                "yaw": float(rng.uniform(-20, 20)),
                "primary": "blue" if seed % 2 == 0 else "red",
            },
        ]
        return {"camera_pos": np.array([0.0, -0.95, 1.15]),
                "target": np.array([0.10, 0.05, 0.18]),
                "blocks": blocks}
    return {
        "camera_pos": np.array([0.0, -0.88, 1.02]),
        "target": np.array([0.05, 0.06, 0.09]),
        "blocks": blocks,
    }


def render(scene: dict, width: int = 640, height: int = 480, fx: float = 610.0,
           noise: float = 0.0015) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])
    R = look_at(scene["camera_pos"], scene["target"])
    origin = scene["camera_pos"]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64),
                         np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(us - K[0, 2]) / fx, (vs - K[1, 2]) / fx,
                         np.ones_like(us)], axis=-1)
    dirs = dirs_cam @ R  # 相机 -> 世界（R 正交，R.T 作用于行向量）

    depth = np.full((height, width), np.inf)
    color = np.zeros((height, width, 3), dtype=np.float32)
    normals = np.zeros((height, width, 3), dtype=np.float64)
    light = np.array([0.35, -0.55, 0.75])
    light /= np.linalg.norm(light)

    # 桌面 z=0，范围 ±1.2m
    t_table = -origin[2] / np.where(np.abs(dirs[..., 2]) < 1e-9, np.nan, dirs[..., 2])
    hit_pt = origin + t_table[..., None] * dirs
    on_table = (np.nan_to_num(t_table, nan=np.inf) > 0) & (np.abs(hit_pt[..., 0]) < 1.2) & (np.abs(hit_pt[..., 1]) < 1.2)
    t_table = np.where(on_table, t_table, np.inf)
    depth = np.where(t_table < depth, t_table, depth)
    color[on_table] = TABLE
    normals[on_table] = np.array([0.0, 0.0, 1.0])

    for block in scene["blocks"]:
        size = block["size"]
        t, n_local, hit_local = intersect_obb(origin, dirs, block["center"],
                                              np.full(3, size / 2.0), block["yaw"])
        better = t < depth
        depth = np.where(better, t, depth)
        with np.errstate(invalid="ignore"):
            n_world = n_local @ rot_z(block["yaw"]).T
        n_world = np.nan_to_num(n_world)
        normals[better] = n_world[better]
        color[better] = _block_color(block, n_local[better], hit_local[better], size)

    mask_valid = np.isfinite(depth)
    depth = np.where(mask_valid, depth, 0.0)

    # 简单漫反射 + 噪声
    rng_noise = np.random.default_rng(seed=1)
    shade = np.clip(0.55 + 0.55 * (normals @ light), 0.35, 1.15)
    tint = rng_noise.uniform(0.92, 1.05, (height, width, 1))
    color = np.clip(color * shade[..., None] * tint, 0, 255)
    color += rng_noise.normal(0, 2.5, color.shape)
    color = np.clip(color, 0, 255).astype(np.uint8)

    if noise > 0:
        sigma = noise * (1.0 + depth ** 2)
        depth = np.where(mask_valid, depth + rng_noise.normal(0, 1.0, depth.shape) * sigma, 0.0)
    depth = np.maximum(depth, 0.0).astype(np.float32)
    return color, depth, K


def _block_color(block: dict, normals_local: np.ndarray, hits_local: np.ndarray,
                 size: float) -> np.ndarray:
    """天块 = 双色拼块（顶面主色 + 侧面上下分层），地块 = 单色。"""
    n = normals_local.shape[0]
    if block["kind"] == "occluder":
        gray = np.array([150, 150, 150], dtype=np.float32)
        return np.repeat(gray[None, :], n, axis=0)
    if block["kind"] != "sky":
        base = RED if block.get("earth_color", "red") == "red" else BLUE
        return np.repeat(base[None, :], n, axis=0)

    primary = BLUE if block.get("primary", "blue") == "blue" else RED
    secondary = RED if np.array_equal(primary, BLUE) else BLUE
    half = size / 2.0
    is_top = normals_local[:, 2] > 0.5
    upper = hits_local[:, 2] > (-half + 0.35 * size)  # 下 35% 为次色
    out = np.empty((n, 3), dtype=np.float32)
    out[:] = np.where(upper[:, None], primary, secondary)
    out[is_top] = primary
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="datasets/synthetic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fx", type=float, default=610.0)
    parser.add_argument("--case", default="pair",
                        choices=["pair", "sky-only", "earth-only", "sky-partial", "stacked"],
                        help="场景类型：并排/仅天块/仅地块/天块被遮挡/天块叠在地块上")
    args = parser.parse_args()

    scene = build_scene(args.seed, args.case)
    color, depth, K = render(scene, args.width, args.height, args.fx)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "rgb.png"), color)
    cv2.imwrite(str(out_dir / "depth.png"), (depth * 1000.0).astype(np.uint16))
    (out_dir / "intrinsics.json").write_text(json.dumps({"K": K.tolist()}, indent=2),
                                             encoding="utf-8")
    meta = {
        "camera_pos": scene["camera_pos"].tolist(),
        "target": scene["target"].tolist(),
        "blocks": [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in b.items()} for b in scene["blocks"]],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(f"已生成合成数据: {out_dir}  (rgb/depth/intrinsics/meta)")


if __name__ == "__main__":
    main()
