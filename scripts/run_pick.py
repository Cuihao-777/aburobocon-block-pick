"""天块 + 地块识别 → 抓取位姿 → 下发机械臂。

用法:
    python3 scripts/run_pick.py                      # 实时相机，按配置后端下发
    python3 scripts/run_pick.py --dry-run            # 只打印不下发
    python3 scripts/run_pick.py --data datasets/sample --once   # 离线单帧
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skyblock.camera import FolderSource, make_source  # noqa: E402
from skyblock.config import load_config  # noqa: E402
from skyblock.grasp import TargetConfirmer, build_message, build_targets  # noqa: E402
from skyblock.pipeline import annotate, run, to_payload  # noqa: E402
from skyblock.transport import make_sender  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="天块/地块抓取目标下发")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data", default=None, help="离线数据集目录")
    parser.add_argument("--once", action="store_true", help="只处理一帧")
    parser.add_argument("--dry-run", action="store_true", help="不实际下发")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--confirm-frames", type=int, default=None,
                        help="覆盖 send.confirm_frames（离线建议 1）")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out or cfg.output.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    offline = args.data is not None
    source = FolderSource(args.data) if offline else make_source(cfg)
    sender = make_sender(cfg)
    confirmer = TargetConfirmer(
        confirm_frames=(args.confirm_frames if args.confirm_frames is not None
                        else (1 if offline else int(cfg.send.confirm_frames))),
        position_tol_m=float(cfg.send.position_tol_m),
        repeat=bool(cfg.send.repeat),
    )
    frame_id = str(cfg.robot.base_frame)

    sent_total = 0
    frame_idx = 0
    with source, sender:
        while True:
            frame = source.read()
            if frame is None:
                break
            t0 = time.perf_counter()
            result = run(frame, cfg)
            targets = build_targets(result, cfg)
            ready = confirmer.update(targets)
            cost_ms = (time.perf_counter() - t0) * 1000.0

            image = annotate(result, cfg)
            cv2.putText(image, f"{cost_ms:.0f} ms", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

            if ready:
                message = build_message(result, ready, frame_id)
                delivered = False
                if args.dry_run:
                    print("[dry-run] " + json.dumps(message, ensure_ascii=False))
                    delivered = True
                elif sender.send(message):
                    print(f"已下发 {len(ready)} 个目标: "
                          + ", ".join(f"{t.label} {t.edge_m * 100:.1f}cm" for t in ready))
                    delivered = True
                if delivered:
                    sent_total += len(ready)
                    (out_dir / f"target_{frame_idx:04d}.json").write_text(
                        json.dumps(message, indent=2, ensure_ascii=False), encoding="utf-8")

            if offline:
                cv2.imwrite(str(out_dir / "pick_annotated.png"), image)
                (out_dir / "result.json").write_text(
                    json.dumps(to_payload(result), indent=2, ensure_ascii=False),
                    encoding="utf-8")

            if not args.headless and not offline:
                cv2.imshow("pick", image)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    cv2.imwrite(str(out_dir / f"pick_{frame_idx:04d}.png"), image)

            frame_idx += 1
            if args.once:
                break

    cv2.destroyAllWindows()
    print(f"处理 {frame_idx} 帧，下发 {sent_total} 个目标")
    return 0 if sent_total > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
