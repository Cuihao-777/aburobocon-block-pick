"""录制一帧 RGB-D 到数据集目录，便于离线复现问题。

用法:
    python3 scripts/record_dataset.py --out datasets/site1
    # 空场景(无物块)录制背景深度，用于 background subtraction
    python3 scripts/record_dataset.py --out data --background
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skyblock.camera import make_source  # noqa: E402
from skyblock.config import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="录制 RGB-D 数据集")
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--frames", type=int, default=30, help="累计多少帧后取中值")
    parser.add_argument("--background", action="store_true",
                        help="只保存 depth.npy 作为背景参考")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    depths, color = [], None
    with make_source(cfg) as source:
        for i, frame in enumerate(source.frames(args.frames)):
            depths.append(frame.depth)
            color = frame.color
            K = frame.K
            if i == 0:
                print(f"首帧 {frame.color.shape[1]}x{frame.color.shape[0]}, "
                      f"fx={K[0, 0]:.1f}")

    if not depths:
        print("没有采集到帧")
        return 2

    stack = np.stack(depths, axis=0)
    median_depth = np.median(stack, axis=0).astype(np.float32)

    if args.background:
        np.save(out_dir / "background_depth.npy", median_depth)
        print(f"背景深度已保存: {out_dir / 'background_depth.npy'}")
        return 0

    cv2.imwrite(str(out_dir / "rgb.png"), color)
    cv2.imwrite(str(out_dir / "depth.png"), (median_depth * 1000.0).astype(np.uint16))
    np.save(out_dir / "depth.npy", median_depth)
    (out_dir / "intrinsics.json").write_text(json.dumps({"K": K.tolist()}, indent=2),
                                             encoding="utf-8")
    print(f"已保存到 {out_dir}（{len(depths)} 帧中值）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
