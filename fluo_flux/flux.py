from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from .io import iter_video_frames_timed, split_channels_bgr
from .preprocess import preprocess_red_channel
from .registration import estimate_shift_xy, shift_mask_to_current_frame
from .types import EdgeAccumulator, EdgeRecord


@dataclass(slots=True)
class FluxParams:
    fps: float
    gaussian_sigma: float
    tophat_radius: int
    bg_r1: int
    bg_r2: int
    registration_upsample: int
    max_shift_px: float
    min_edge_length_px: float
    min_roi_area_px: int
    near_zero_flux_threshold: float


def _ring_mask(base: np.ndarray, r1: int, r2: int) -> np.ndarray:
    if r2 <= r1:
        raise ValueError("bg_r2 must be > bg_r1")
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1, 2 * r1 + 1))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))
    d1 = cv2.dilate(base.astype(np.uint8), k1).astype(bool)
    d2 = cv2.dilate(base.astype(np.uint8), k2).astype(bool)
    return d2 & (~d1)


def compute_flux_for_sample(
    video_path,
    green_ref: np.ndarray,
    edges: list[EdgeRecord],
    analysis_mask_ref: np.ndarray,
    params: FluxParams,
    max_frames: int = -1,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[int, EdgeAccumulator],
    list[dict[str, float]],
    dict[str, float],
]:
    accum = {e.edge_id: EdgeAccumulator() for e in edges}
    records: list[dict[str, float]] = []
    shift_track: list[dict[str, float]] = []
    read_frames_time = 0.0
    registration_time = 0.0
    flux_time = 0.0

    rings_ref = {e.edge_id: _ring_mask(e.roi_mask_ref, params.bg_r1, params.bg_r2) for e in edges}

    for frame_idx, frame, read_sec in iter_video_frames_timed(video_path, max_frames=max_frames):
        read_frames_time += read_sec
        flux_t0 = perf_counter()
        green, red = split_channels_bgr(frame)
        red_p = preprocess_red_channel(red, params.gaussian_sigma, params.tophat_radius)
        reg_t0 = perf_counter()
        dx, dy = estimate_shift_xy(green_ref, green, upsample_factor=params.registration_upsample)
        registration_time += perf_counter() - reg_t0
        shift_abs = float(np.hypot(dx, dy))
        shift_bad = shift_abs > params.max_shift_px
        if shift_bad:
            dx, dy = 0.0, 0.0
        shift_track.append({"frame": frame_idx, "dx": dx, "dy": dy, "shift_abs": shift_abs})

        analysis_mask_t = shift_mask_to_current_frame(analysis_mask_ref, dx, dy)

        for e in edges:
            roi_t = shift_mask_to_current_frame(e.roi_mask_ref, dx, dy)
            ring_t = shift_mask_to_current_frame(rings_ref[e.edge_id], dx, dy)
            valid_roi = roi_t & analysis_mask_t
            roi_area = int(valid_roi.sum())
            if roi_area <= 0:
                continue

            s = float(red_p[valid_roi].sum())
            ring_vals = red_p[ring_t]
            b = float(np.median(ring_vals)) if ring_vals.size > 0 else 0.0
            b_total = b * roi_area
            net = max(0.0, s - b_total)

            a = accum[e.edge_id]
            a.s_values.append(s)
            a.bg_values.append(b)
            a.roi_area_values.append(roi_area)
            a.net_values.append(net)
            if shift_bad:
                a.flags.add("registration_shift_exceed_max")

            records.append(
                {
                    "frame": frame_idx,
                    "edge_id": e.edge_id,
                    "S": s,
                    "bg_median": b,
                    "B": b_total,
                    "Net": net,
                    "roi_area_px": roi_area,
                    "dx": dx,
                    "dy": dy,
                    "shift_abs": shift_abs,
                }
            )
        flux_time += perf_counter() - flux_t0

    frame_df = pd.DataFrame.from_records(records)
    summary_rows: list[dict[str, float | str]] = []
    duration_sec = 0.0
    if shift_track:
        duration_sec = (max(x["frame"] for x in shift_track) + 1) / params.fps
    for e in edges:
        a = accum[e.edge_id]
        flux_sum = float(np.sum(a.net_values))
        flux_per_second = flux_sum / duration_sec if duration_sec > 0 else 0.0
        flux_per_second_per_length = (
            flux_per_second / e.edge_length_px if e.edge_length_px > 0 else 0.0
        )
        roi_area_med = int(np.median(a.roi_area_values)) if a.roi_area_values else 0

        if e.edge_length_px < params.min_edge_length_px:
            a.flags.add("edge_too_short")
        if roi_area_med < params.min_roi_area_px:
            a.flags.add("roi_area_too_small")
        if len(a.net_values) > 0 and float(np.mean(a.net_values)) < params.near_zero_flux_threshold:
            a.flags.add("flux_near_zero")

        summary_rows.append(
            {
                "edge_id": e.edge_id,
                "edge_length_px": e.edge_length_px,
                "r_edge_px": e.r_edge_px,
                "roi_area_px": roi_area_med,
                "flux_sum": flux_sum,
                "flux_per_second": flux_per_second,
                "flux_per_second_per_length": flux_per_second_per_length,
                "n_frames_used": len(a.net_values),
                "qc_flag": "|".join(sorted(a.flags)) if a.flags else "ok",
            }
        )
    summary_df = pd.DataFrame.from_records(summary_rows)
    timing = {
        "read_frames_time": read_frames_time,
        "registration_time": registration_time,
        "flux_time": flux_time,
    }
    return frame_df, summary_df, accum, shift_track, timing
