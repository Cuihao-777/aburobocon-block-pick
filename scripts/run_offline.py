"""离线跑一遍流程：读数据集里的 RGB-D，输出标注图与四角点 JSON。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skyblock.camera import FolderSource  # noqa: E402
from skyblock.config import load_config  # noqa: E402
from skyblock.pipeline import annotate, debug_mosaic, run, to_payload  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="离线 RGB-D 天块识别")
    parser.add_argument("--data", default=str(ROOT / "datasets" / "sample"),
                        help="包含 rgb.png / depth.png / intrinsics.json 的目录")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="输出目录，默认用 config.output.out_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out or cfg.output.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with FolderSource(args.data) as source:
        frame = source.read()
    if frame is None:
        print("未读取到帧")
        return 2

    result = run(frame, cfg)
    payload = to_payload(result)
    image = annotate(result, cfg)

    cv2.imwrite(str(out_dir / "annotated.png"), image)
    if bool(cfg.output.save_debug):
        cv2.imwrite(str(out_dir / "debug_mosaic.png"), debug_mosaic(result))
    (out_dir / "result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"物块数: {len(result.blocks)}")
    for block in result.blocks:
        print(f"  #{block.index} {block.decision.text:<12} "
              f"边长={block.edge_est * 100:6.2f}cm ±{block.edge_std * 100:.2f} "
              f"置信度={block.decision.confidence:.2f} 面数={len(block.faces)} "
              f"边界完整={block.boundary.complete}")
    for note in result.notes:
        print(f"  · {note}")

    if result.sky is not None and result.sky.skybox is not None:
        print("天块四角点(px):", result.sky.skybox.corners_xy)
    else:
        print("未检出天块")
    print(f"结果已写入 {out_dir}")
    return 0 if result.sky is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
