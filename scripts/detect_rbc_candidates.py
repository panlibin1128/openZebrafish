from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from fluo_flux.io import (
    get_video_meta,
    iter_video_frames,
    load_mask,
    representative_green_median,
    single_sample_from_video,
    split_channels_bgr,
)
from fluo_flux.preprocess import normalize_for_view, preprocess_red_channel
from fluo_flux.registration import estimate_shift_xy, shift_mask_to_current_frame
from fluo_flux.vessel_graph import segment_vessels_from_green


@dataclass(slots=True)
class RBCParams:
    bbox_margin: int = 20
    vessel_dilate_radius: int = 2
    motion_window_k: int = 1
    motion_gauss_sigma: float = 0.8
    dog_sigma_small: float = 0.8
    dog_sigma_large: float = 1.8
    threshold_percentile: float = 99.5
    threshold_alpha: float = 0.45
    min_area_px: int = 10
    max_area_px: int = 1200
    min_elongation: float = 1.25
    min_solidity: float = 0.2
    min_vessel_overlap: float = 0.2
    direction_sigma_deg: float = 25.0
    direction_max_deg: float = 40.0
    track_match_dist_px: float = 8.0
    static_dist_px: float = 2.0
    static_n_frames: int = 3
    dir_window: int = 9
    weight_motion: float = 1.0
    weight_shape: float = 0.3
    weight_vessel: float = 0.8
    weight_dir: float = 0.8
    weight_static_penalty: float = 2.0
    per_frame_min_keep: int = 5
    highlight_bg_sigma: float = 3.2
    highlight_percentile: float = 99.3
    highlight_alpha: float = 0.65
    highlight_min_area_px: int = 6
    highlight_max_area_px: int = 1500
    highlight_merge_dist_px: float = 8.0
    highlight_motion_boost: float = 1.2


@dataclass(slots=True)
class FrameData:
    frame_idx: int
    red_roi: np.ndarray
    analysis_mask_roi: np.ndarray
    vessel_mask_roi: np.ndarray


@dataclass(slots=True)
class Candidate:
    frame_idx: int
    x: int
    y: int
    w: int
    h: int
    area_px: int
    centroid_x: float
    centroid_y: float
    major_axis: float
    minor_axis: float
    elongation: float
    eccentricity: float
    solidity: float
    mean_intensity: float
    vessel_overlap: float
    region_theta: float
    vessel_theta: float
    angle_diff_deg: float
    score_motion: float
    score_shape: float
    score_vessel: float
    score_dir: float
    score_total: float
    is_static_suppressed: bool
    static_run_len: int
    status_tag: str
    threshold: float


def _parse_bool(x: str) -> bool:
    v = x.strip().lower()
    if v in {"1", "true", "t", "yes", "y"}:
        return True
    if v in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {x}")


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _resolve_params(cfg: dict) -> RBCParams:
    rcfg = cfg.get("rbc_detect", {})
    return RBCParams(
        bbox_margin=int(rcfg.get("bbox_margin", 20)),
        vessel_dilate_radius=int(rcfg.get("vessel_dilate_radius", 2)),
        motion_window_k=int(rcfg.get("motion_window_k", 1)),
        motion_gauss_sigma=float(rcfg.get("motion_gauss_sigma", 0.8)),
        dog_sigma_small=float(rcfg.get("dog_sigma_small", 0.8)),
        dog_sigma_large=float(rcfg.get("dog_sigma_large", 1.8)),
        threshold_percentile=float(rcfg.get("threshold_percentile", 99.5)),
        threshold_alpha=float(rcfg.get("threshold_alpha", 0.45)),
        min_area_px=int(rcfg.get("min_area_px", 10)),
        max_area_px=int(rcfg.get("max_area_px", 1200)),
        min_elongation=float(rcfg.get("min_elongation", 1.25)),
        min_solidity=float(rcfg.get("min_solidity", 0.2)),
        min_vessel_overlap=float(rcfg.get("min_vessel_overlap", 0.2)),
        direction_sigma_deg=float(rcfg.get("direction_sigma_deg", 25.0)),
        direction_max_deg=float(rcfg.get("direction_max_deg", 40.0)),
        track_match_dist_px=float(rcfg.get("track_match_dist_px", 8.0)),
        static_dist_px=float(rcfg.get("static_dist_px", 2.0)),
        static_n_frames=int(rcfg.get("static_n_frames", 3)),
        dir_window=int(rcfg.get("dir_window", 9)),
        weight_motion=float(rcfg.get("weight_motion", 1.0)),
        weight_shape=float(rcfg.get("weight_shape", 0.3)),
        weight_vessel=float(rcfg.get("weight_vessel", 0.8)),
        weight_dir=float(rcfg.get("weight_dir", 0.8)),
        weight_static_penalty=float(rcfg.get("weight_static_penalty", 2.0)),
        per_frame_min_keep=int(rcfg.get("per_frame_min_keep", 5)),
        highlight_bg_sigma=float(rcfg.get("highlight_bg_sigma", 3.2)),
        highlight_percentile=float(rcfg.get("highlight_percentile", 99.3)),
        highlight_alpha=float(rcfg.get("highlight_alpha", 0.65)),
        highlight_min_area_px=int(rcfg.get("highlight_min_area_px", 6)),
        highlight_max_area_px=int(rcfg.get("highlight_max_area_px", 1500)),
        highlight_merge_dist_px=float(rcfg.get("highlight_merge_dist_px", 8.0)),
        highlight_motion_boost=float(rcfg.get("highlight_motion_boost", 1.2)),
    )


def _bbox_from_mask(mask: np.ndarray, margin: int) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if ys.size == 0:
        raise RuntimeError("analysis_mask is empty. Check tumor/heart masks.")
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(mask.shape[0], int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(mask.shape[1], int(xs.max()) + margin + 1)
    return y0, y1, x0, x1


def _normalize_pi_half(theta: float) -> float:
    return float(((theta + (np.pi / 2.0)) % np.pi) - (np.pi / 2.0))


def _angle_distance_deg(a: float, b: float) -> float:
    d = abs(_normalize_pi_half(a - b))
    return float(np.degrees(d))


def _circular_mean_orientation(theta: np.ndarray) -> float:
    if theta.size == 0:
        return float("nan")
    s = float(np.mean(np.sin(2.0 * theta)))
    c = float(np.mean(np.cos(2.0 * theta)))
    if abs(s) < 1e-8 and abs(c) < 1e-8:
        return float("nan")
    return _normalize_pi_half(0.5 * float(np.arctan2(s, c)))


def _pca_orientation_from_coords(ys: np.ndarray, xs: np.ndarray) -> float:
    if ys.size < 2:
        return float("nan")
    pts = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
    ctr = np.mean(pts, axis=0)
    centered = pts - ctr
    cov = centered.T @ centered
    vals, vecs = np.linalg.eigh(cov)
    v = vecs[:, int(np.argmax(vals))]
    theta = float(np.arctan2(v[1], v[0]))
    return _normalize_pi_half(theta)


def _get_local_vessel_theta(theta_field: np.ndarray, valid_mask: np.ndarray, cx: float, cy: float, win: int) -> float:
    h, w = theta_field.shape
    r = max(1, int(win // 2))
    x0 = max(0, int(round(cx)) - r)
    x1 = min(w, int(round(cx)) + r + 1)
    y0 = max(0, int(round(cy)) - r)
    y1 = min(h, int(round(cy)) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return float("nan")
    local_valid = valid_mask[y0:y1, x0:x1]
    if not np.any(local_valid):
        return float("nan")
    local_theta = theta_field[y0:y1, x0:x1][local_valid]
    return _circular_mean_orientation(local_theta)


def _to_uint8(x: np.ndarray) -> np.ndarray:
    x0 = x.astype(np.float32)
    x0 = x0 - float(np.min(x0))
    m = float(np.max(x0))
    if m <= 1e-8:
        return np.zeros_like(x0, dtype=np.uint8)
    return np.clip((x0 / m) * 255.0, 0, 255).astype(np.uint8)


def _build_vessel_ref_mask(green_ref: np.ndarray, analysis_mask_ref: np.ndarray, cfg: dict) -> np.ndarray:
    green_cfg = cfg.get("green_preprocess", {})
    vessel_cfg = cfg.get("vessel_seg", {})
    vessel_raw = segment_vessels_from_green(
        green_ref=green_ref,
        blur_sigma=float(green_cfg.get("gaussian_sigma", vessel_cfg.get("blur_sigma", 1.2))),
        tophat_radius=int(green_cfg.get("tophat_radius", 0)),
        threshold_method=str(vessel_cfg.get("threshold_method", "otsu")),
        threshold_offset=float(vessel_cfg.get("threshold_offset", 0.0)),
        threshold_scale=float(vessel_cfg.get("threshold_scale", 1.0)),
        use_frangi=bool(vessel_cfg.get("use_frangi", False)),
        frangi_scale_range=tuple(vessel_cfg.get("frangi_scale_range", [1, 6])),
        frangi_scale_step=int(vessel_cfg.get("frangi_scale_step", 1)),
        close_radius=int(vessel_cfg.get("close_radius", 1)),
        small_holes_px=int(vessel_cfg.get("remove_small_holes", 0)),
        small_objects_px=int(vessel_cfg.get("remove_small_objects", 0)),
        min_area_px=int(vessel_cfg.get("min_area_px", 30)),
    )
    return vessel_raw & analysis_mask_ref


def _temporal_motion(red_stack: list[np.ndarray], k: int) -> list[np.ndarray]:
    n = len(red_stack)
    out: list[np.ndarray] = []
    for i in range(n):
        a = max(0, i - k)
        b = min(n, i + k + 1)
        bg = np.median(np.stack(red_stack[a:b], axis=0), axis=0).astype(np.float32)
        m = np.clip(red_stack[i] - bg, 0.0, None)
        out.append(m)
    return out


def _enhance_motion(motion: np.ndarray, params: RBCParams) -> np.ndarray:
    x = motion.astype(np.float32)
    if params.motion_gauss_sigma > 0:
        x = cv2.GaussianBlur(x, (0, 0), params.motion_gauss_sigma)
    g1 = cv2.GaussianBlur(x, (0, 0), params.dog_sigma_small)
    g2 = cv2.GaussianBlur(x, (0, 0), params.dog_sigma_large)
    return np.clip(g1 - g2, 0.0, None)


def _threshold_motion(motion_gated: np.ndarray, gate: np.ndarray, params: RBCParams) -> tuple[np.ndarray, float]:
    vals = motion_gated[gate]
    if vals.size == 0:
        return np.zeros_like(motion_gated, dtype=bool), 0.0
    p = float(np.clip(params.threshold_percentile, 90.0, 100.0))
    q_thr = float(np.percentile(vals, p)) * float(params.threshold_alpha)
    otsu_thr = float(threshold_otsu(vals)) if vals.size >= 32 else q_thr
    thr = max(q_thr, otsu_thr)
    bw = motion_gated > thr
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw_u8 = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, k)
    bw_u8 = cv2.morphologyEx(bw_u8, cv2.MORPH_CLOSE, k)
    return bw_u8 > 0, thr


def _threshold_map(
    x_gated: np.ndarray,
    gate: np.ndarray,
    percentile: float,
    alpha: float,
) -> tuple[np.ndarray, float]:
    vals = x_gated[gate]
    if vals.size == 0:
        return np.zeros_like(x_gated, dtype=bool), 0.0
    p = float(np.clip(percentile, 90.0, 100.0))
    q_thr = float(np.percentile(vals, p)) * float(alpha)
    otsu_thr = float(threshold_otsu(vals)) if vals.size >= 32 else q_thr
    thr = max(q_thr, otsu_thr)
    bw = x_gated > thr
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw_u8 = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, k_open)
    bw_u8 = cv2.morphologyEx(bw_u8, cv2.MORPH_CLOSE, k_close)
    return bw_u8 > 0, thr


def _enhance_local_highlight(red_roi: np.ndarray, params: RBCParams) -> np.ndarray:
    u8 = _to_uint8(red_roi)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8).astype(np.float32)
    bg = cv2.GaussianBlur(clahe, (0, 0), params.highlight_bg_sigma)
    return np.clip(clahe - bg, 0.0, None)


def _build_direction_field(vessel_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    skel = skeletonize(vessel_mask > 0)
    if not np.any(skel):
        z = np.zeros_like(vessel_mask, dtype=np.float32)
        return z, skel, np.zeros_like(vessel_mask, dtype=bool)
    s = cv2.GaussianBlur(skel.astype(np.float32), (0, 0), 1.2)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    theta_normal = np.arctan2(gy, gx)
    theta_tangent = theta_normal + (np.pi / 2.0)
    theta_tangent = ((theta_tangent + np.pi) % (2.0 * np.pi)) - np.pi
    valid = skel & (mag > 1e-3)
    return theta_tangent.astype(np.float32), skel, valid


def _extract_candidates(
    frame: FrameData,
    motion_enh: np.ndarray,
    params: RBCParams,
    y0: int,
    x0: int,
) -> tuple[list[Candidate], np.ndarray, np.ndarray, np.ndarray, float]:
    vessel_dilate_r = max(0, int(params.vessel_dilate_radius))
    if vessel_dilate_r > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * vessel_dilate_r + 1, 2 * vessel_dilate_r + 1),
        )
        vessel_gate = cv2.dilate(frame.vessel_mask_roi.astype(np.uint8), k) > 0
    else:
        vessel_gate = frame.vessel_mask_roi.copy()

    gate = frame.analysis_mask_roi & vessel_gate
    gate_f = gate.astype(np.float32)
    motion_gated = motion_enh * gate_f
    highlight_map = _enhance_local_highlight(frame.red_roi, params)
    highlight_gated = highlight_map * gate_f
    bw, thr = _threshold_motion(motion_gated, gate, params)
    theta_field, skel, theta_valid = _build_direction_field(vessel_gate)

    lab = label(bw, connectivity=2)
    props = regionprops(lab, intensity_image=motion_gated)
    out: list[Candidate] = []

    for p in props:
        area = int(p.area)
        if area < params.min_area_px or area > params.max_area_px:
            continue

        y_min, x_min, y_max, x_max = p.bbox
        h = int(y_max - y_min)
        w = int(x_max - x_min)
        if h <= 0 or w <= 0:
            continue

        major = float(max(p.axis_major_length, 1e-6))
        minor = float(max(p.axis_minor_length, 1e-6))
        elong = float(major / minor)
        if elong < params.min_elongation:
            continue
        solidity = float(p.solidity) if p.solidity is not None else 0.0
        if solidity < params.min_solidity:
            continue

        rr, cc = p.coords[:, 0], p.coords[:, 1]
        region_mask = np.zeros_like(bw, dtype=bool)
        region_mask[rr, cc] = True
        vessel_overlap = float(np.mean(vessel_gate[region_mask])) if area > 0 else 0.0

        cy = float(p.centroid[0])
        cx = float(p.centroid[1])
        region_theta = _pca_orientation_from_coords(rr, cc)
        vessel_theta = _get_local_vessel_theta(theta_field, theta_valid, cx=cx, cy=cy, win=params.dir_window)
        has_dir = not np.isnan(region_theta) and not np.isnan(vessel_theta)
        angle_deg = _angle_distance_deg(region_theta, vessel_theta) if has_dir else 0.0

        score_motion = float(p.intensity_mean * np.log1p(area))
        score_shape = float(max(0.0, np.log(max(elong, 1.0))) + float(p.eccentricity))
        score_vessel = vessel_overlap
        score_dir = float(np.exp(-((angle_deg / max(1.0, params.direction_sigma_deg)) ** 2))) if has_dir else 0.6

        c = Candidate(
            frame_idx=frame.frame_idx,
            x=int(x0 + x_min),
            y=int(y0 + y_min),
            w=w,
            h=h,
            area_px=area,
            centroid_x=float(x0 + cx),
            centroid_y=float(y0 + cy),
            major_axis=major,
            minor_axis=minor,
            elongation=elong,
            eccentricity=float(p.eccentricity),
            solidity=solidity,
            mean_intensity=float(p.intensity_mean),
            vessel_overlap=vessel_overlap,
            region_theta=float(region_theta if not np.isnan(region_theta) else 0.0),
            vessel_theta=float(vessel_theta if not np.isnan(vessel_theta) else 0.0),
            angle_diff_deg=angle_deg,
            score_motion=score_motion,
            score_shape=score_shape,
            score_vessel=score_vessel,
            score_dir=score_dir,
            score_total=0.0,
            is_static_suppressed=False,
            static_run_len=0,
            status_tag="",
            threshold=float(thr),
        )
        out.append(c)

    # High-recall local-highlight pass for bright missed spots/streak fragments.
    bw_h, thr_h = _threshold_map(
        x_gated=highlight_gated,
        gate=gate,
        percentile=params.highlight_percentile,
        alpha=params.highlight_alpha,
    )
    lab_h = label(bw_h, connectivity=2)
    props_h = regionprops(lab_h, intensity_image=highlight_gated)

    for p in props_h:
        area = int(p.area)
        if area < params.highlight_min_area_px or area > params.highlight_max_area_px:
            continue

        y_min, x_min, y_max, x_max = p.bbox
        h = int(y_max - y_min)
        w = int(x_max - x_min)
        if h <= 0 or w <= 0:
            continue

        major = float(max(p.axis_major_length, 1e-6))
        minor = float(max(p.axis_minor_length, 1e-6))
        elong = float(major / minor)
        solidity = float(p.solidity) if p.solidity is not None else 0.0
        if solidity < (params.min_solidity * 0.75):
            continue

        rr, cc = p.coords[:, 0], p.coords[:, 1]
        region_mask = np.zeros_like(bw_h, dtype=bool)
        region_mask[rr, cc] = True
        vessel_overlap = float(np.mean(vessel_gate[region_mask])) if area > 0 else 0.0
        if vessel_overlap < (params.min_vessel_overlap * 0.7):
            continue

        cy = float(p.centroid[0])
        cx = float(p.centroid[1])
        region_theta = _pca_orientation_from_coords(rr, cc)
        vessel_theta = _get_local_vessel_theta(theta_field, theta_valid, cx=cx, cy=cy, win=params.dir_window)
        has_dir = not np.isnan(region_theta) and not np.isnan(vessel_theta)
        angle_deg = _angle_distance_deg(region_theta, vessel_theta) if has_dir else 0.0

        score_motion = float(params.highlight_motion_boost * p.intensity_mean * np.log1p(area))
        score_shape = float(max(0.0, np.log(max(elong, 1.0))) + float(p.eccentricity))
        score_vessel = vessel_overlap
        score_dir = float(np.exp(-((angle_deg / max(1.0, params.direction_sigma_deg)) ** 2))) if has_dir else 0.6

        cand = Candidate(
            frame_idx=frame.frame_idx,
            x=int(x0 + x_min),
            y=int(y0 + y_min),
            w=w,
            h=h,
            area_px=area,
            centroid_x=float(x0 + cx),
            centroid_y=float(y0 + cy),
            major_axis=major,
            minor_axis=minor,
            elongation=elong,
            eccentricity=float(p.eccentricity),
            solidity=solidity,
            mean_intensity=float(p.intensity_mean),
            vessel_overlap=vessel_overlap,
            region_theta=float(region_theta if not np.isnan(region_theta) else 0.0),
            vessel_theta=float(vessel_theta if not np.isnan(vessel_theta) else 0.0),
            angle_diff_deg=angle_deg,
            score_motion=score_motion,
            score_shape=score_shape,
            score_vessel=score_vessel,
            score_dir=score_dir,
            score_total=0.0,
            is_static_suppressed=False,
            static_run_len=0,
            status_tag="H",
            threshold=float(thr_h),
        )

        merged = False
        for i, old in enumerate(out):
            d = float(np.hypot(cand.centroid_x - old.centroid_x, cand.centroid_y - old.centroid_y))
            if d <= params.highlight_merge_dist_px:
                if cand.score_motion > old.score_motion:
                    out[i] = cand
                merged = True
                break
        if not merged:
            out.append(cand)

    return out, motion_gated, bw, skel, float(thr)


def _temporal_filter(cands_by_frame: list[list[Candidate]], params: RBCParams) -> None:
    tracks: dict[int, tuple[float, float, int]] = {}
    next_tid = 1
    prev_ids: list[int] = []

    for frame_cands in cands_by_frame:
        used_prev: set[int] = set()
        cur_ids: list[int] = []

        for c in frame_cands:
            best_tid = -1
            best_d = 1e9
            for tid in prev_ids:
                if tid in used_prev:
                    continue
                px, py, _ = tracks[tid]
                d = float(np.hypot(c.centroid_x - px, c.centroid_y - py))
                if d < best_d and d <= params.track_match_dist_px:
                    best_d = d
                    best_tid = tid

            if best_tid < 0:
                tid = next_tid
                next_tid += 1
                static_run = 0
            else:
                tid = best_tid
                used_prev.add(tid)
                px, py, prev_static = tracks[tid]
                disp = float(np.hypot(c.centroid_x - px, c.centroid_y - py))
                static_run = prev_static + 1 if disp < params.static_dist_px else 0

            tracks[tid] = (c.centroid_x, c.centroid_y, static_run)
            cur_ids.append(tid)
            c.static_run_len = static_run
            c.is_static_suppressed = static_run >= params.static_n_frames

            penalty = params.weight_static_penalty if c.is_static_suppressed else 0.0
            dir_soft_penalty = 0.5 if c.angle_diff_deg > params.direction_max_deg else 0.0
            vessel_soft_penalty = 0.8 if c.vessel_overlap < params.min_vessel_overlap else 0.0
            c.score_total = (
                params.weight_motion * c.score_motion
                + params.weight_shape * c.score_shape
                + params.weight_vessel * c.score_vessel
                + params.weight_dir * c.score_dir
                - penalty
                - dir_soft_penalty
                - vessel_soft_penalty
            )

            tag = ""
            if c.is_static_suppressed:
                tag += "S"
            if c.angle_diff_deg > params.direction_max_deg:
                tag += "D"
            if c.vessel_overlap < params.min_vessel_overlap:
                tag += "V"
            c.status_tag = tag

        prev_ids = cur_ids


def _annotate_frame(red_roi: np.ndarray, cands: list[Candidate], out_path: Path, x0: int, y0: int) -> None:
    v = (normalize_for_view(red_roi) * 255.0).astype(np.uint8)
    vis = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)

    for i, c in enumerate(sorted(cands, key=lambda z: z.score_total, reverse=True), start=1):
        xx = c.x - x0
        yy = c.y - y0
        color = (0, 255, 255)
        if "S" in c.status_tag:
            color = (0, 0, 255)
        elif "D" in c.status_tag:
            color = (255, 0, 0)
        elif "V" in c.status_tag:
            color = (255, 0, 255)

        cv2.rectangle(vis, (xx, yy), (xx + c.w, yy + c.h), color, 1)
        label_txt = f"{i}{c.status_tag}"
        cv2.putText(
            vis,
            label_txt,
            (xx, max(0, yy - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_path), vis)


def _save_debug_images(
    debug_dir: Path,
    frame_idx: int,
    motion: np.ndarray,
    bw: np.ndarray,
    skel: np.ndarray,
    theta_field: np.ndarray,
    theta_valid: np.ndarray,
) -> None:
    motion_png = _to_uint8(motion)
    cv2.imwrite(str(debug_dir / f"frame_{frame_idx:04d}_motion.png"), motion_png)
    cv2.imwrite(str(debug_dir / f"frame_{frame_idx:04d}_bw.png"), (bw.astype(np.uint8) * 255))
    cv2.imwrite(str(debug_dir / f"frame_{frame_idx:04d}_skeleton.png"), (skel.astype(np.uint8) * 255))

    # Sparse direction field preview
    h, w = theta_field.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    step = max(8, min(h, w) // 40)
    for y in range(0, h, step):
        for x in range(0, w, step):
            if not theta_valid[y, x]:
                continue
            t = float(theta_field[y, x])
            dx = int(round(5.0 * np.cos(t)))
            dy = int(round(5.0 * np.sin(t)))
            cv2.arrowedLine(
                canvas,
                (x - dx, y - dy),
                (x + dx, y + dy),
                (0, 200, 255),
                1,
                tipLength=0.2,
            )
    cv2.imwrite(str(debug_dir / f"frame_{frame_idx:04d}_dirfield.png"), canvas)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect RBC-like red-channel candidates and annotate frames")
    p.add_argument("--video", required=True, help="Path to AVI video")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--max_frames", type=int, default=10, help="Max frames to process (-1 for full)")
    p.add_argument(
        "--use_analysis_mask",
        type=_parse_bool,
        default=True,
        help="Use analysis mask (tumor minus heart) with frame-wise shift correction",
    )
    p.add_argument("--topk", type=int, default=30, help="Top K candidates in final CSV")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "motion_preview"
    debug_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_config(Path(args.config))
    params = _resolve_params(cfg)

    sample = single_sample_from_video(video_path)
    meta = get_video_meta(video_path)

    ref_frames = int(cfg.get("reference_frames", 50))
    if args.max_frames > 0:
        ref_frames = min(ref_frames, int(args.max_frames))

    green_ref = representative_green_median(video_path, ref_frames)
    tumor = load_mask(sample.tumor_mask_path, (meta.height, meta.width))
    heart = (
        load_mask(sample.heart_mask_path, (meta.height, meta.width))
        if sample.heart_mask_path is not None
        else np.zeros((meta.height, meta.width), dtype=bool)
    )
    analysis_mask_ref = tumor & (~heart)

    vessel_mask_ref = _build_vessel_ref_mask(green_ref, analysis_mask_ref, cfg)
    y0, y1, x0, x1 = _bbox_from_mask(analysis_mask_ref, margin=max(0, params.bbox_margin))

    red_cfg = cfg.get("red_preprocess", {})
    reg_cfg = cfg.get("registration", {})
    gaussian_sigma = float(red_cfg.get("gaussian_sigma", 1.0))
    tophat_radius = int(red_cfg.get("tophat_radius", 5))
    upsample_factor = int(reg_cfg.get("upsample_factor", 10))
    max_shift_px = float(reg_cfg.get("max_shift_px", 20.0))

    frames: list[FrameData] = []
    for frame_idx, frame in iter_video_frames(video_path, max_frames=int(args.max_frames)):
        green, red = split_channels_bgr(frame)
        red_p = preprocess_red_channel(red, gaussian_sigma=gaussian_sigma, tophat_radius=tophat_radius)

        dx, dy = estimate_shift_xy(green_ref, green, upsample_factor=upsample_factor)
        if float(np.hypot(dx, dy)) > max_shift_px:
            dx, dy = 0.0, 0.0

        if bool(args.use_analysis_mask):
            analysis_t = shift_mask_to_current_frame(analysis_mask_ref, dx, dy)
            vessel_t = shift_mask_to_current_frame(vessel_mask_ref, dx, dy)
        else:
            analysis_t = np.ones_like(analysis_mask_ref, dtype=bool)
            vessel_t = np.ones_like(vessel_mask_ref, dtype=bool)

        frames.append(
            FrameData(
                frame_idx=frame_idx,
                red_roi=red_p[y0:y1, x0:x1],
                analysis_mask_roi=analysis_t[y0:y1, x0:x1],
                vessel_mask_roi=vessel_t[y0:y1, x0:x1],
            )
        )

    if not frames:
        raise RuntimeError("No frames to process.")

    red_stack = [f.red_roi for f in frames]
    motion_raw = _temporal_motion(red_stack, k=max(0, params.motion_window_k))

    all_frame_candidates: list[list[Candidate]] = []
    per_frame_keep: list[list[Candidate]] = []

    for idx, f in enumerate(frames):
        motion_enh = _enhance_motion(motion_raw[idx], params)
        cands, motion_g, bw, skel, _ = _extract_candidates(
            frame=f,
            motion_enh=motion_enh,
            params=params,
            y0=y0,
            x0=x0,
        )
        all_frame_candidates.append(cands)

        theta_field, _, theta_valid = _build_direction_field(f.vessel_mask_roi)
        _save_debug_images(
            debug_dir=debug_dir,
            frame_idx=f.frame_idx,
            motion=motion_g,
            bw=bw,
            skel=skel,
            theta_field=theta_field,
            theta_valid=theta_valid,
        )

    _temporal_filter(all_frame_candidates, params)

    n_frames = max(1, len(all_frame_candidates))
    topk_per_frame = max(params.per_frame_min_keep, int(np.ceil((int(args.topk) * 2) / n_frames)))
    for cands in all_frame_candidates:
        c_sorted = sorted(cands, key=lambda c: c.score_total, reverse=True)
        per_frame_keep.append(c_sorted[:topk_per_frame])

    flat = [c for arr in per_frame_keep for c in arr]
    global_keep = sorted(flat, key=lambda c: c.score_total, reverse=True)[: int(args.topk)]

    keep_by_frame: dict[int, list[Candidate]] = {}
    for c in global_keep:
        keep_by_frame.setdefault(c.frame_idx, []).append(c)

    for f in frames:
        ann_path = out_dir / f"frame_{f.frame_idx:04d}_red_annotated.png"
        _annotate_frame(
            red_roi=f.red_roi,
            cands=keep_by_frame.get(f.frame_idx, []),
            out_path=ann_path,
            x0=x0,
            y0=y0,
        )

    rows: list[dict] = []
    for rank, c in enumerate(global_keep, start=1):
        rows.append(
            {
                "frame": f"frame_{c.frame_idx:04d}_red.png",
                "rank": int(rank),
                "score": round(float(c.score_total), 2),
                "x": int(c.x),
                "y": int(c.y),
                "w": int(c.w),
                "h": int(c.h),
                "area_px": int(c.area_px),
                "cx": round(float(c.centroid_x), 2),
                "cy": round(float(c.centroid_y), 2),
                "aspect_ratio": round(float(c.w / max(1.0, c.h)), 2),
                "threshold": round(float(c.threshold), 2),
                "score_total": round(float(c.score_total), 4),
                "score_motion": round(float(c.score_motion), 4),
                "score_shape": round(float(c.score_shape), 4),
                "score_vessel": round(float(c.score_vessel), 4),
                "score_dir": round(float(c.score_dir), 4),
                "angle_diff_deg": round(float(c.angle_diff_deg), 3),
                "major_axis": round(float(c.major_axis), 3),
                "minor_axis": round(float(c.minor_axis), 3),
                "elongation": round(float(c.elongation), 4),
                "vessel_overlap": round(float(c.vessel_overlap), 4),
                "centroid_x": round(float(c.centroid_x), 3),
                "centroid_y": round(float(c.centroid_y), 3),
                "is_static_suppressed": bool(c.is_static_suppressed),
                "status_tag": c.status_tag,
                "frame_idx": int(c.frame_idx),
            }
        )

    out_csv = out_dir / f"rbc_candidates_top{int(args.topk)}.csv"
    pd.DataFrame.from_records(rows).to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
