from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class VideoMeta:
    path: Path
    sample_id: str
    fps: float
    frame_count: int
    height: int
    width: int


@dataclass(slots=True)
class SamplePaths:
    sample_id: str
    video_path: Path
    tumor_mask_path: Path
    heart_mask_path: Path | None


@dataclass(slots=True)
class EdgeRecord:
    edge_id: int
    centerline_mask: np.ndarray
    centerline_coords: np.ndarray
    edge_length_px: float
    r_edge_px: float
    roi_mask_ref: np.ndarray
    branch_touch: bool = False


@dataclass(slots=True)
class EdgeAccumulator:
    net_values: list[float] = field(default_factory=list)
    roi_area_values: list[int] = field(default_factory=list)
    bg_values: list[float] = field(default_factory=list)
    s_values: list[float] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)
