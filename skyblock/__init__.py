"""ABURobocon 2027 Earth/Sky Block 视觉识别与抓取目标生成。"""

from .camera import FolderSource, RealSenseSource, make_source
from .config import load_config
from .grasp import (GraspTarget, TargetConfirmer, build_message, build_targets,
                    load_extrinsic)
from .pipeline import Block, PipelineResult, annotate, run, to_payload
from .transport import make_sender

__all__ = [
    "FolderSource",
    "RealSenseSource",
    "make_source",
    "load_config",
    "Block",
    "PipelineResult",
    "run",
    "annotate",
    "to_payload",
    "GraspTarget",
    "TargetConfirmer",
    "build_targets",
    "build_message",
    "load_extrinsic",
    "make_sender",
]
__version__ = "0.2.0"
