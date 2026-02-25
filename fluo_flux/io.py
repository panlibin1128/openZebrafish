from __future__ import annotations

import fnmatch
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .types import SamplePaths, VideoMeta


def scan_avi_samples(input_dir: Path, include_pattern: str | None = None) -> list[Path]:
    videos = sorted(input_dir.rglob("*.avi"))
    if not include_pattern:
        return videos
    filtered: list[Path] = []
    for p in videos:
        rel = p.relative_to(input_dir).as_posix()
        if fnmatch.fnmatch(rel, include_pattern) or fnmatch.fnmatch(p.name, include_pattern):
            filtered.append(p)
    return filtered


def pair_masks(video_path: Path) -> tuple[Path, Path | None]:
    stem = video_path.stem
    tumor = video_path.with_name(f"{stem}_tumor_mask.png")
    heart = video_path.with_name(f"{stem}_heart_mask.png")
    if not tumor.exists():
        raise FileNotFoundError(f"Missing tumor mask: {tumor}")
    return tumor, (heart if heart.exists() else None)


def build_sample_paths(input_dir: Path, include_pattern: str | None = None) -> list[SamplePaths]:
    samples: list[SamplePaths] = []
    for video_path in scan_avi_samples(input_dir, include_pattern=include_pattern):
        tumor_path, heart_path = pair_masks(video_path)
        sample_id = video_path.stem
        samples.append(
            SamplePaths(
                sample_id=sample_id,
                video_path=video_path,
                tumor_mask_path=tumor_path,
                heart_mask_path=heart_path,
            )
        )
    return samples


def single_sample_from_video(video_path: Path) -> SamplePaths:
    tumor_path, heart_path = pair_masks(video_path)
    return SamplePaths(
        sample_id=video_path.stem,
        video_path=video_path,
        tumor_mask_path=tumor_path,
        heart_mask_path=heart_path,
    )


def get_video_meta(video_path: Path) -> VideoMeta:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS from video: {video_path}")
    return VideoMeta(
        path=video_path,
        sample_id=video_path.stem,
        fps=fps,
        frame_count=frame_count,
        height=height,
        width=width,
    )


def iter_video_frames(video_path: Path, max_frames: int = -1):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    idx = 0
    while True:
        if max_frames >= 0 and idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame
        idx += 1
    cap.release()


def iter_video_frames_timed(video_path: Path, max_frames: int = -1):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    idx = 0
    while True:
        if max_frames >= 0 and idx >= max_frames:
            break
        t0 = perf_counter()
        ok, frame = cap.read()
        read_sec = perf_counter() - t0
        if not ok:
            break
        yield idx, frame, read_sec
        idx += 1
    cap.release()


def split_channels_bgr(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if frame.ndim == 2:
        f = frame.astype(np.float32)
        return f, f
    green = frame[:, :, 1].astype(np.float32)
    red = frame[:, :, 2].astype(np.float32)
    return green, red


def load_mask(mask_path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Cannot read mask: {mask_path}")
    if mask.shape != expected_shape:
        raise ValueError(
            f"Mask size mismatch for {mask_path}: {mask.shape} != {expected_shape}"
        )
    return mask > 0


def representative_green_median(video_path: Path, n_frames: int) -> np.ndarray:
    stack: list[np.ndarray] = []
    for i, frame in iter_video_frames(video_path):
        g, _ = split_channels_bgr(frame)
        stack.append(g)
        if i + 1 >= n_frames:
            break
    if not stack:
        raise RuntimeError(f"No frames in video: {video_path}")
    arr = np.stack(stack, axis=0)
    return np.median(arr, axis=0).astype(np.float32)
