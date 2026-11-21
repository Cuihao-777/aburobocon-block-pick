"""RealSense 实时识别：预览标注结果，按 s 存图，按 q 退出。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skyblock.camera import make_source  # noqa: E402
from skyblock.config import load_config  # noqa: E402
from skyblock.pipeline import annotate, run, to_payload  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="RealSense 实时天块识别")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--headless", action="store_true", help="无显示环境只打印结果")
    parser.add_argument("--print-every", type=int, default=1, help="每 N 帧打印一次 JSON")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out or cfg.output.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with make_source(cfg) as source:
        frame_idx = 0
        last_save = 0.0
        while True:
            frame = source.read()
            if frame is None:
                break
            t0 = time.perf_counter()
            result = run(frame, cfg)
            cost_ms = (time.perf_counter() - t0) * 1000.0
            image = annotate(result, cfg)
            cv2.putText(image, f"{cost_ms:.0f} ms", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

            sky = result.sky
            if frame_idx % max(1, args.print_every) == 0:
                payload = to_payload(result)
                print(json.dumps({
                    "frame": frame_idx,
                    "ms": round(cost_ms, 1),
                    "sky": payload.get("sky", {}).get("edge_cm") if sky else None,
                    "corners_px": payload.get("corners_px"),
                    "label": payload.get("sky", {}).get("label") if sky else "none",
                }, ensure_ascii=False))

            if args.headless:
                frame_idx += 1
                continue

            cv2.imshow("skyblock", image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and time.time() - last_save > 0.5:
                last_save = time.time()
                cv2.imwrite(str(out_dir / f"annotated_{frame_idx:04d}.png"), image)
                (out_dir / f"result_{frame_idx:04d}.json").write_text(
                    json.dumps(to_payload(result), indent=2, ensure_ascii=False),
                    encoding="utf-8")
                print(f"已保存第 {frame_idx} 帧")
            frame_idx += 1

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
