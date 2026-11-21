"""标定边缘补偿 edge_bias_px：用已知真实边长的物块，让实测均值对准真值。

用法:
    python3 tools/calibrate.py --data datasets/sky-only --truth 0.20
    python3 tools/calibrate.py --data datasets/a datasets/b --truth 0.20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skyblock.camera import FolderSource  # noqa: E402
from skyblock.config import load_config  # noqa: E402
from skyblock.pipeline import run  # noqa: E402


def measure(frames, bias: float, config_path: str | None) -> list[float]:
    cfg = load_config(config_path, overrides={"measure.edge_bias_px": bias})
    values: list[float] = []
    for frame in frames:
        result = run(frame, cfg)
        if not result.blocks:
            continue
        main = max(result.blocks, key=lambda b: b.n_points)
        values.append(main.edge_est)
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="标定边缘补偿量")
    parser.add_argument("--data", nargs="+", required=True, help="数据集目录（可多个）")
    parser.add_argument("--truth", type=float, required=True, help="真实边长(m)，如 0.20")
    parser.add_argument("--config", default=None)
    parser.add_argument("--grid", type=float, default=4.0, help="扫描上限(像素)")
    parser.add_argument("--step", type=float, default=0.25)
    args = parser.parse_args()

    frames = []
    for path in args.data:
        with FolderSource(path) as source:
            frame = source.read()
        if frame is not None:
            frames.append(frame)
    if not frames:
        print("没有可用数据")
        return 2

    grid = np.arange(0.0, args.grid + 1e-9, args.step)
    rows = []
    for bias in grid:
        values = measure(frames, float(bias), args.config)
        if not values:
            continue
        median = float(np.median(values))
        rows.append((float(bias), median, abs(median - args.truth)))

    if not rows:
        print("所有 bias 下都没测到物块，请检查数据与配置")
        return 2

    print(f"{'bias_px':>8} {'median_cm':>10} {'err_mm':>8}")
    for bias, median, err in rows:
        print(f"{bias:8.2f} {median * 100:10.2f} {err * 1000:8.2f}")

    best = min(rows, key=lambda r: r[2])
    print(f"\n建议 edge_bias_px = {best[0]:.2f}  "
          f"(中位 {best[1] * 100:.2f}cm, 残差 {best[2] * 1000:.1f}mm)")
    print("把它写进 config/default.yaml 的 measure.edge_bias_px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
