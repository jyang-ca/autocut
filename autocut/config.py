from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    window_sec: float = 2.0
    stride_sec: float = 1.0
    embed_n_mfcc: int = 20
    faiss_topk: int = 8
    dp_lambda_smooth: float = 1.0
    dp_mu_jump: float = 4.0
    dp_jump_thr_windows: int = 6
    cut_jump_seconds: float = 4.0
    min_segment_sec: float = 2.0
    out_w: int = 1920
    out_h: int = 1080
    out_fps: int = 30


DEFAULT_CONFIG = AppConfig()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
