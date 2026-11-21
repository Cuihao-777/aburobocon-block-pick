"""用合成数据的真值评估抓取位姿精度（无外参，比较相机系下的误差）。

用法:
    python3 tools/verify_pose.py --data datasets/sample
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skyblock.camera import FolderSource  # noqa: E402
from skyblock.config import load_config  # noqa: E402
from skyblock.grasp import build_targets  # noqa: E402
from skyblock.pipeline import run  # noqa: E402
from tools.simulate_scene import look_at  # noqa: E402


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def angle_diff_mod90(a: float, b: float) -> float:
    d = abs((a - b) % 90.0)
    return min(d, 90.0 - d)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "datasets" / "sample"))
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    meta = json.loads((Path(args.data) / "meta.json").read_text(encoding="utf-8"))
    cam_pos = np.array(meta["camera_pos"], dtype=np.float64)
    R_wc = look_at(cam_pos, np.array(meta["target"], dtype=np.float64))

    cfg = load_config(args.config)
    with FolderSource(args.data) as source:
        frame = source.read()
    result = run(frame, cfg)
    targets = build_targets(result, cfg)

    print(f"{'block':12s} {'truth_edge':>10s} {'est_edge':>9s} "
          f"{'pos_err_mm':>10s} {'yaw_err_deg':>11s}")
    errors = []
    for block in meta["blocks"]:
        if block["kind"] == "occluder":
            continue
        truth_edge = float(block["size"])
        truth_center_cam = R_wc @ (np.array(block["center"]) - cam_pos)
        truth_axis_world = np.array([np.cos(np.radians(block["yaw"])),
                                     np.sin(np.radians(block["yaw"])), 0.0])

        match = min(
            (t for t in targets if abs(t.edge_m - truth_edge) < 0.06),
            key=lambda t: np.linalg.norm(t.grasp_position - truth_center_cam),
            default=None,
        )
        if match is None:
            print(f"{block['name']:12s} {truth_edge * 100:9.1f}cm  未生成匹配目标")
            continue

        pos_err = float(np.linalg.norm(match.grasp_position - truth_center_cam)) * 1000
        tool_x_base = quat_to_rot(match.quaternion)[:, 0]
        tool_x_world = R_wc.T @ tool_x_base
        est_yaw = float(np.degrees(np.arctan2(tool_x_world[1], tool_x_world[0])))
        truth_yaw = float(np.degrees(np.arctan2(truth_axis_world[1], truth_axis_world[0])))
        yaw_err = angle_diff_mod90(est_yaw, truth_yaw)

        errors.append((pos_err, yaw_err))
        print(f"{block['name']:12s} {truth_edge * 100:9.1f}cm {match.edge_m * 100:8.1f}cm "
              f"{pos_err:10.1f} {yaw_err:11.1f}")

    if errors:
        pos = np.array([e[0] for e in errors])
        yaw = np.array([e[1] for e in errors])
        print(f"\n位置误差: 均值 {pos.mean():.1f}mm, 最大 {pos.max():.1f}mm")
        print(f"yaw 误差: 均值 {yaw.mean():.1f}°, 最大 {yaw.max():.1f}° (mod 90)")
        ok = pos.max() < 15.0 and yaw.max() < 5.0
        print("PASS" if ok else "FAIL (阈值: 位置<15mm, yaw<5°)")
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
