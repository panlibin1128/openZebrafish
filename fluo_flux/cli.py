from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from .flux import FluxParams, compute_flux_for_sample
from .io import (
    build_sample_paths,
    get_video_meta,
    load_mask,
    representative_green_median,
    single_sample_from_video,
)
from .qc import make_qc_overlay_video, save_binary_mask_png, save_edge_id_map
from .vessel_graph import segment_vessels_from_green, skeleton_to_edges


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _effective_max_frames(cfg: dict, cli_max_frames: int) -> int:
    if cli_max_frames >= 0:
        return cli_max_frames
    runtime_cfg = cfg.get("runtime", {})
    return int(runtime_cfg.get("max_frames", -1))


def _graph_cache_key(sample, cfg: dict, meta) -> str:
    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    tumor_sig = {
        "path": str(sample.tumor_mask_path),
        "mtime": sample.tumor_mask_path.stat().st_mtime,
        "size": sample.tumor_mask_path.stat().st_size,
        "sha256": _file_sha256(sample.tumor_mask_path),
    }
    heart_sig = None
    if sample.heart_mask_path is not None:
        heart_sig = {
            "path": str(sample.heart_mask_path),
            "mtime": sample.heart_mask_path.stat().st_mtime,
            "size": sample.heart_mask_path.stat().st_size,
            "sha256": _file_sha256(sample.heart_mask_path),
        }

    data = {
        "sample": sample.sample_id,
        "video_path": str(sample.video_path),
        "video_mtime": sample.video_path.stat().st_mtime,
        "video_size": sample.video_path.stat().st_size,
        "reference_frames": int(cfg["reference_frames"]),
        "green_preprocess": cfg.get("green_preprocess", {}),
        "vessel_seg": cfg["vessel_seg"],
        "roi_adaptive": cfg["roi_adaptive"],
        "shape": [meta.height, meta.width],
        "analysis_mask_applied": True,
        "tumor_mask": tumor_sig,
        "heart_mask": heart_sig,
    }
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _save_graph_cache(cache_path: Path, cache_key: str, vessel_mask, edge_id_map, edges, skeleton, node_map):
    shape_hw = np.array(vessel_mask.shape, dtype=np.int32)
    roi_masks = [np.packbits(e.roi_mask_ref.reshape(-1).astype(np.uint8)) for e in edges]
    centerline_masks = [np.packbits(e.centerline_mask.reshape(-1).astype(np.uint8)) for e in edges]
    centerline_coords = [e.centerline_coords for e in edges]
    np.savez_compressed(
        cache_path,
        cache_key=np.array(cache_key),
        shape_hw=shape_hw,
        vessel_mask=vessel_mask.astype(np.uint8),
        edge_id_map=edge_id_map.astype(np.int32),
        skeleton=skeleton.astype(np.uint8),
        node_map=node_map.astype(np.uint8),
        edge_ids=np.array([e.edge_id for e in edges], dtype=np.int32),
        edge_lengths=np.array([e.edge_length_px for e in edges], dtype=np.float32),
        r_edges=np.array([e.r_edge_px for e in edges], dtype=np.float32),
        branch_touches=np.array([int(e.branch_touch) for e in edges], dtype=np.uint8),
        roi_masks=np.array(roi_masks, dtype=object),
        centerline_masks=np.array(centerline_masks, dtype=object),
        centerline_coords=np.array(centerline_coords, dtype=object),
    )


def _load_graph_cache(cache_path: Path, cache_key: str):
    from .types import EdgeRecord

    if not cache_path.exists():
        return None
    z = np.load(cache_path, allow_pickle=True)
    if str(z["cache_key"].item()) != cache_key:
        return None
    h, w = [int(x) for x in z["shape_hw"]]
    vessel_mask = z["vessel_mask"].astype(bool)
    edge_id_map = z["edge_id_map"].astype(np.int32)
    skeleton = z["skeleton"].astype(bool)
    node_map = z["node_map"].astype(bool)
    edges = []
    for i, edge_id in enumerate(z["edge_ids"]):
        roi_bits = np.asarray(z["roi_masks"][i], dtype=np.uint8)
        cl_bits = np.asarray(z["centerline_masks"][i], dtype=np.uint8)
        roi = np.unpackbits(roi_bits).astype(bool)[: h * w].reshape(h, w)
        cl = np.unpackbits(cl_bits).astype(bool)[: h * w].reshape(h, w)
        coords = z["centerline_coords"][i]
        edges.append(
            EdgeRecord(
                edge_id=int(edge_id),
                centerline_mask=cl,
                centerline_coords=coords,
                edge_length_px=float(z["edge_lengths"][i]),
                r_edge_px=float(z["r_edges"][i]),
                roi_mask_ref=roi,
                branch_touch=bool(z["branch_touches"][i]),
            )
        )
    return vessel_mask, edge_id_map, edges, skeleton, node_map


def _process_one(sample, out_dir: Path, cfg: dict, cli_max_frames: int) -> dict[str, str]:
    sample_out = out_dir / sample.sample_id
    sample_out.mkdir(parents=True, exist_ok=True)
    max_frames = _effective_max_frames(cfg, cli_max_frames)
    timings = {
        "read_frames_time": 0.0,
        "registration_time": 0.0,
        "flux_time": 0.0,
        "qc_render_time": 0.0,
        "vessel_graph_time": 0.0,
        "cache_hit": False,
        "max_frames": max_frames,
        "analysis_mask_applied": True,
        "tumor_mask_path": str(sample.tumor_mask_path),
        "heart_mask_path": str(sample.heart_mask_path) if sample.heart_mask_path else None,
    }

    meta = get_video_meta(sample.video_path)
    ref_frames = int(cfg["reference_frames"])
    if max_frames > 0:
        ref_frames = min(ref_frames, max_frames)
    green_ref = representative_green_median(sample.video_path, ref_frames)
    tumor = load_mask(sample.tumor_mask_path, (meta.height, meta.width))
    heart = (
        load_mask(sample.heart_mask_path, (meta.height, meta.width))
        if sample.heart_mask_path is not None
        else np.zeros((meta.height, meta.width), dtype=bool)
    )
    analysis_mask = tumor & (~heart)

    cache_path = sample_out / "vessel_graph.npz"
    cache_key = _graph_cache_key(sample, cfg, meta)
    graph_cached = _load_graph_cache(cache_path, cache_key)
    if graph_cached is None:
        vg_t0 = perf_counter()
        green_cfg = cfg.get("green_preprocess", {})
        vessel_cfg = cfg.get("vessel_seg", {})
        vessel_mask_raw = segment_vessels_from_green(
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
        vessel_mask = vessel_mask_raw & analysis_mask
        edge_id_map, edges, skeleton, node_map = skeleton_to_edges(
            vessel_mask,
            r_min=float(cfg["roi_adaptive"]["r_min"]),
            r_max=float(cfg["roi_adaptive"]["r_max"]),
            safety_factor=float(cfg["roi_adaptive"]["safety_factor"]),
        )
        timings["vessel_graph_time"] = perf_counter() - vg_t0
        _save_graph_cache(cache_path, cache_key, vessel_mask, edge_id_map, edges, skeleton, node_map)
    else:
        vessel_mask, edge_id_map, edges, skeleton, node_map = graph_cached
        timings["cache_hit"] = True

    save_binary_mask_png(sample_out / "vessel_mask.png", vessel_mask)
    save_binary_mask_png(sample_out / "skeleton.png", skeleton)

    params = FluxParams(
        fps=meta.fps,
        gaussian_sigma=float(cfg["red_preprocess"]["gaussian_sigma"]),
        tophat_radius=int(cfg["red_preprocess"]["tophat_radius"]),
        bg_r1=int(cfg["background"]["ring_r1"]),
        bg_r2=int(cfg["background"]["ring_r2"]),
        registration_upsample=int(cfg["registration"]["upsample_factor"]),
        max_shift_px=float(cfg["registration"]["max_shift_px"]),
        min_edge_length_px=float(cfg["qc"]["min_edge_length_px"]),
        min_roi_area_px=int(cfg["qc"]["min_roi_area_px"]),
        near_zero_flux_threshold=float(cfg["qc"]["near_zero_flux_threshold"]),
    )
    frame_df, summary_df, _, shift_track, flux_timing = compute_flux_for_sample(
        video_path=sample.video_path,
        green_ref=green_ref,
        edges=edges,
        analysis_mask_ref=analysis_mask,
        params=params,
        max_frames=max_frames,
    )
    timings["read_frames_time"] = float(flux_timing["read_frames_time"])
    timings["registration_time"] = float(flux_timing["registration_time"])
    timings["flux_time"] = float(flux_timing["flux_time"])

    summary_df.insert(0, "sample_id", sample.sample_id)
    frame_df.insert(0, "sample_id", sample.sample_id)

    edge_csv = sample_out / "edge_flux_summary.csv"
    frame_csv = sample_out / "edge_flux_per_frame.csv"
    shift_csv = sample_out / "registration_shifts.csv"
    summary_df.to_csv(edge_csv, index=False)
    frame_df.to_csv(frame_csv, index=False)
    pd.DataFrame(shift_track).to_csv(shift_csv, index=False)

    save_edge_id_map(
        out_path=sample_out / "edge_id_map.png",
        edge_id_map=edge_id_map,
        node_map=node_map,
        label_ids=bool(cfg["qc"]["edge_id_label"]),
    )
    qc_t0 = perf_counter()
    make_qc_overlay_video(
        video_path=sample.video_path,
        out_path=sample_out / "qc_overlay.mp4",
        edges=edges,
        skeleton=skeleton,
        analysis_mask_ref=analysis_mask,
        fps_in=meta.fps,
        sample_every_k_frames=int(cfg["qc"]["overlay_sample_every_k"]),
        shift_track=shift_track,
        max_frames=max_frames,
    )
    timings["qc_render_time"] = perf_counter() - qc_t0
    with (sample_out / "timing.json").open("w", encoding="utf-8") as f:
        json.dump(timings, f, ensure_ascii=False, indent=2)

    return {
        "sample_id": sample.sample_id,
        "edge_csv": str(edge_csv),
        "frame_csv": str(frame_csv),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch flux proxy from dual-channel AVI")
    p.add_argument(
        "--in",
        dest="input_dir",
        default=".",
        help="Input root directory for recursive scan",
    )
    p.add_argument("--out", dest="out_dir", required=True, help="Output directory")
    p.add_argument("--config", dest="config", required=True, help="YAML config")
    p.add_argument("--workers", dest="workers", type=int, default=4)
    p.add_argument("--video", dest="video", default=None, help="Process a single AVI file")
    p.add_argument(
        "--include",
        dest="include",
        default=None,
        help="Glob filter for recursive scan, e.g. '1.avi' or '**/1.avi'",
    )
    p.add_argument(
        "--max_frames",
        dest="max_frames",
        type=int,
        default=-1,
        help="Quick mode: process only first N frames (-1 uses config or full).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.video is not None and args.include is not None:
        raise RuntimeError("Use either --video or --include, not both")
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _load_config(Path(args.config))
    if args.video is not None:
        video_path = Path(args.video)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        samples = [single_sample_from_video(video_path)]
    else:
        samples = build_sample_paths(input_dir, include_pattern=args.include)
    if not samples:
        if args.include:
            raise RuntimeError(
                f"No AVI samples found under {input_dir} matching include pattern: {args.include}"
            )
        raise RuntimeError(f"No samples found under: {input_dir}")

    futures = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for s in samples:
            futures.append(ex.submit(_process_one, s, out_dir, cfg, int(args.max_frames)))
        for f in as_completed(futures):
            _ = f.result()

    all_rows = []
    for sample in samples:
        path = out_dir / sample.sample_id / "edge_flux_summary.csv"
        if path.exists():
            all_rows.append(pd.read_csv(path))
    if all_rows:
        merged = pd.concat(all_rows, axis=0, ignore_index=True)
        merged.to_csv(out_dir / "all_samples_edges_summary.csv", index=False)
        merged.to_csv(out_dir / "master_results.csv", index=False)


if __name__ == "__main__":
    main()
