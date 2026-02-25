from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .io import iter_video_frames, split_channels_bgr
from .preprocess import normalize_for_view
from .registration import shift_mask_to_current_frame
from .types import EdgeRecord
from .vessel_graph import mask_to_contours


def save_binary_mask_png(out_path: Path, mask: np.ndarray) -> None:
    cv2.imwrite(str(out_path), mask.astype(np.uint8) * 255)


def save_edge_id_map(
    out_path: Path,
    edge_id_map: np.ndarray,
    node_map: np.ndarray,
    label_ids: bool = True,
) -> None:
    h, w = edge_id_map.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    max_id = int(edge_id_map.max())
    for edge_id in range(1, max_id + 1):
        mask = edge_id_map == edge_id
        if not np.any(mask):
            continue
        rng = np.random.default_rng(edge_id)
        color = tuple(int(x) for x in rng.integers(40, 255, size=3))
        canvas[mask] = color
        if label_ids:
            ys, xs = np.where(mask)
            y = int(np.median(ys))
            x = int(np.median(xs))
            cv2.putText(
                canvas,
                str(edge_id),
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    bp = np.where(node_map)
    for y, x in zip(bp[0], bp[1]):
        cv2.circle(canvas, (int(x), int(y)), 1, (255, 0, 0), -1)
    cv2.imwrite(str(out_path), canvas)


def make_qc_overlay_video(
    video_path: Path,
    out_path: Path,
    edges: list[EdgeRecord],
    skeleton: np.ndarray,
    analysis_mask_ref: np.ndarray,
    fps_in: float,
    sample_every_k_frames: int,
    shift_track: list[dict[str, float]],
    max_frames: int = -1,
) -> None:
    shift_lookup = {int(x["frame"]): (float(x["dx"]), float(x["dy"])) for x in shift_track}
    writer = None
    skel_pts = np.where(skeleton)
    for frame_idx, frame in iter_video_frames(video_path, max_frames=max_frames):
        if frame_idx % sample_every_k_frames != 0:
            continue
        green, red = split_channels_bgr(frame)
        g = normalize_for_view(green)
        r = normalize_for_view(red)
        rgb = np.stack([r, g, np.zeros_like(r)], axis=-1)
        vis = (rgb * 255).astype(np.uint8)
        dx, dy = shift_lookup.get(frame_idx, (0.0, 0.0))

        a_mask = shift_mask_to_current_frame(analysis_mask_ref, dx, dy)
        cnts = mask_to_contours(a_mask)
        cv2.drawContours(vis, cnts, -1, (0, 255, 255), 1)

        for e in edges:
            roi = shift_mask_to_current_frame(e.roi_mask_ref, dx, dy)
            c = mask_to_contours(roi)
            cv2.drawContours(vis, c, -1, (255, 255, 255), 1)

        vis[skel_pts[0], skel_pts[1], :] = (255, 255, 0)
        cv2.putText(
            vis,
            f"frame={frame_idx}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        if writer is None:
            h, w = vis.shape[:2]
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, fps_in / sample_every_k_frames), (w, h))
        writer.write(vis)

    if writer is not None:
        writer.release()
