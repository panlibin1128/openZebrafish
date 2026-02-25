from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from fluo_flux.io import get_video_meta, load_mask, pair_masks, representative_green_median
from fluo_flux.qc import save_binary_mask_png, save_edge_id_map
from fluo_flux.vessel_graph import segment_vessels_from_green, skeleton_to_edges


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Auto-tune vessel graph parameters")
    p.add_argument("--video", required=True, help="Path to sample AVI")
    p.add_argument("--config", required=True, help="Base config yaml")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--max_frames", type=int, default=-1, help="Frames used to build representative image")
    p.add_argument("--stage1_budget", type=int, default=None)
    p.add_argument("--stage2_topk", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--bbox_margin", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--tune_downsample",
        type=int,
        default=None,
        help="Downsample factor for search-stage evaluation. Final before/after QC uses full resolution.",
    )
    return p.parse_args()


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _dump_yaml(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def _set_tuned_params(cfg: dict, param: dict) -> dict:
    out = copy.deepcopy(cfg)
    out.setdefault("green_preprocess", {})
    out.setdefault("vessel_seg", {})
    out.setdefault("qc", {})
    out["green_preprocess"]["tophat_radius"] = int(param["green_tophat_radius"])
    out["green_preprocess"]["gaussian_sigma"] = float(param["green_gaussian_sigma"])
    out["vessel_seg"]["threshold_method"] = str(param["threshold_method"])
    out["vessel_seg"]["threshold_offset"] = float(param["threshold_offset"])
    out["vessel_seg"]["use_frangi"] = bool(param["use_frangi"])
    out["vessel_seg"]["frangi_scale_range"] = [
        int(param["frangi_scale_min"]),
        int(param["frangi_scale_max"]),
    ]
    out["vessel_seg"]["frangi_scale_step"] = int(param["frangi_scale_step"])
    out["vessel_seg"]["close_radius"] = int(param["close_radius"])
    out["vessel_seg"]["remove_small_holes"] = int(param["remove_small_holes"])
    out["vessel_seg"]["remove_small_objects"] = int(param["remove_small_objects"])
    out["qc"]["min_edge_length_px"] = int(param["min_edge_length_px"])
    return out


def _param_key(param: dict) -> str:
    s = json.dumps(param, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _bbox_from_mask(mask: np.ndarray, margin: int) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if ys.size == 0:
        raise RuntimeError("analysis_mask is empty. Check tumor/heart masks.")
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(mask.shape[0], int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(mask.shape[1], int(xs.max()) + margin + 1)
    return y0, y1, x0, x1


def _paste_to_full(shape_hw: tuple[int, int], bbox: tuple[int, int, int, int], roi: np.ndarray) -> np.ndarray:
    y0, y1, x0, x1 = bbox
    out = np.zeros(shape_hw, dtype=roi.dtype)
    out[y0:y1, x0:x1] = roi
    return out


def _resolve_tune_defaults(cfg: dict, args: argparse.Namespace) -> tuple[int, int, int, int, int]:
    tune = cfg.get("tune", {})
    stage1_budget = int(args.stage1_budget if args.stage1_budget is not None else tune.get("stage1_budget", 60))
    stage2_topk = int(args.stage2_topk if args.stage2_topk is not None else tune.get("stage2_topk", 5))
    bbox_margin = int(args.bbox_margin if args.bbox_margin is not None else tune.get("bbox_margin", 20))
    seed = int(args.seed if args.seed is not None else tune.get("seed", 0))
    tune_downsample = int(args.tune_downsample if args.tune_downsample is not None else tune.get("tune_downsample", 2))
    return stage1_budget, stage2_topk, bbox_margin, seed, tune_downsample


def _evaluate(
    param: dict,
    base_cfg: dict,
    green_ref: np.ndarray,
    analysis_mask: np.ndarray,
    baseline: dict,
):
    cfg = _set_tuned_params(base_cfg, param)
    vessel_cfg = cfg["vessel_seg"]
    green_cfg = cfg["green_preprocess"]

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
    vessel_mask = vessel_raw & analysis_mask
    edge_id_map, edges, skeleton, node_map = skeleton_to_edges(
        vessel_mask,
        r_min=float(cfg["roi_adaptive"]["r_min"]),
        r_max=float(cfg["roi_adaptive"]["r_max"]),
        safety_factor=float(cfg["roi_adaptive"]["safety_factor"]),
    )

    edge_count = int(len(edges))
    edge_lengths = np.asarray([float(e.edge_length_px) for e in edges], dtype=np.float32)
    tiny_len = int(param["min_edge_length_px"])
    tiny_count = int(np.sum(edge_lengths < tiny_len)) if edge_lengths.size > 0 else 0
    tiny_edge_ratio = float(tiny_count / max(edge_count, 1))
    skeleton_length_px = int(skeleton.sum())
    vessel_area_px = int(vessel_mask.sum())
    comp_n, _ = cv2.connectedComponents(vessel_mask.astype(np.uint8), connectivity=8)
    components = int(max(comp_n - 1, 0))
    mean_radius = float(np.mean([e.r_edge_px for e in edges])) if edges else 0.0
    median_edge_length = float(np.median(edge_lengths)) if edge_lengths.size > 0 else 0.0
    p25_edge_length = float(np.percentile(edge_lengths, 25)) if edge_lengths.size > 0 else 0.0
    longest_edge_length = float(np.max(edge_lengths)) if edge_lengths.size > 0 else 0.0
    length_std = float(np.std(edge_lengths)) if edge_lengths.size > 0 else 0.0

    h, w = vessel_mask.shape
    bbox_diag = float(np.hypot(h, w))
    median_edge_length_norm = float(median_edge_length / max(1.0, bbox_diag))
    p25_edge_length_norm = float(p25_edge_length / max(1.0, bbox_diag))
    longest_edge_length_norm = float(longest_edge_length / max(1.0, bbox_diag))

    area_ratio = vessel_area_px / max(1.0, baseline["vessel_area_px"])
    area_penalty = 0.0 if 0.6 <= area_ratio <= 1.4 else min(6.0, abs(np.log(max(area_ratio, 1e-6))) * 4.0)

    tiny_penalty_ratio = float(tiny_edge_ratio * (1.5 if tiny_edge_ratio > 0.35 else 1.0))
    score_edge_count_term = -0.5 * float(edge_count)
    score_components_term = -0.8 * float(components)
    score_tiny_term = -3.0 * tiny_penalty_ratio
    score_median_term = 1.5 * median_edge_length_norm
    score_p25_term = 1.0 * p25_edge_length_norm
    score_longest_term = 0.8 * longest_edge_length_norm
    score_area_penalty_term = -float(area_penalty)
    baseline_median = float(baseline.get("median_edge_length", max(1.0, median_edge_length)))
    score_median_guard_term = -2.0 if median_edge_length < 0.8 * baseline_median else 0.0

    score = (
        score_edge_count_term
        + score_components_term
        + score_tiny_term
        + score_median_term
        + score_p25_term
        + score_longest_term
        + score_area_penalty_term
        + score_median_guard_term
    )

    row = {
        **param,
        "edge_count": edge_count,
        "tiny_edge_ratio": tiny_edge_ratio,
        "skeleton_length_px": skeleton_length_px,
        "vessel_area_px": vessel_area_px,
        "components": components,
        "mean_radius": mean_radius,
        "median_edge_length": median_edge_length,
        "p25_edge_length": p25_edge_length,
        "longest_edge_length": longest_edge_length,
        "length_std": length_std,
        "bbox_diag": bbox_diag,
        "median_edge_length_norm": median_edge_length_norm,
        "p25_edge_length_norm": p25_edge_length_norm,
        "longest_edge_length_norm": longest_edge_length_norm,
        "area_ratio_vs_baseline": float(area_ratio),
        "score_edge_count_term": score_edge_count_term,
        "score_components_term": score_components_term,
        "score_tiny_term": score_tiny_term,
        "score_median_term": score_median_term,
        "score_p25_term": score_p25_term,
        "score_longest_term": score_longest_term,
        "score_area_penalty_term": score_area_penalty_term,
        "score_median_guard_term": score_median_guard_term,
        "score": float(score),
    }
    artifacts = {
        "vessel_mask": vessel_mask,
        "edge_id_map": edge_id_map,
        "skeleton": skeleton,
        "node_map": node_map,
    }
    return row, artifacts


def _downsample_image(img: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return img
    h, w = img.shape
    nh = max(1, h // factor)
    nw = max(1, w // factor)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def _downsample_mask(mask: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return mask
    h, w = mask.shape
    nh = max(1, h // factor)
    nw = max(1, w // factor)
    x = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    return x > 0


def _stage1_candidates() -> list[dict]:
    pool = []
    for tr, gs, tm, to, cr, rh, ro, ml in itertools.product(
        [15, 25, 35],
        [0.5, 1.0, 1.5],
        ["otsu", "yen"],
        [-0.05, -0.02, 0.0],
        [1, 2, 3, 4],
        [0, 50, 150, 300],
        [0, 30, 80, 150],
        [5, 10, 15, 20],
    ):
        pool.append(
            {
                "green_tophat_radius": tr,
                "green_gaussian_sigma": gs,
                "threshold_method": tm,
                "threshold_offset": to,
                "use_frangi": False,
                "frangi_scale_min": 1,
                "frangi_scale_max": 6,
                "frangi_scale_step": 1,
                "close_radius": cr,
                "remove_small_holes": rh,
                "remove_small_objects": ro,
                "min_edge_length_px": ml,
            }
        )
    return pool


def _stage2_expand(top_rows: list[dict]) -> list[dict]:
    out = []
    for r in top_rows:
        base = {
            "green_tophat_radius": int(r["green_tophat_radius"]),
            "green_gaussian_sigma": float(r["green_gaussian_sigma"]),
            "threshold_method": str(r["threshold_method"]),
            "threshold_offset": float(r["threshold_offset"]),
            "close_radius": int(r["close_radius"]),
            "remove_small_holes": int(r["remove_small_holes"]),
            "remove_small_objects": int(r["remove_small_objects"]),
            "min_edge_length_px": int(r["min_edge_length_px"]),
        }
        for uf, rg, st in itertools.product(
            [False, True],
            [(1, 4), (1, 6), (1, 8)],
            [1, 2],
        ):
            cand = dict(base)
            cand["use_frangi"] = bool(uf)
            cand["frangi_scale_min"] = int(rg[0])
            cand["frangi_scale_max"] = int(rg[1])
            cand["frangi_scale_step"] = int(st)
            out.append(cand)
    return out


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    config_path = Path(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    cfg = _load_yaml(config_path)
    stage1_budget, stage2_topk, bbox_margin, seed, tune_factor = _resolve_tune_defaults(cfg, args)
    meta = get_video_meta(video_path)
    tumor_path, heart_path = pair_masks(video_path)
    tumor = load_mask(tumor_path, (meta.height, meta.width))
    heart = load_mask(heart_path, (meta.height, meta.width)) if heart_path else np.zeros((meta.height, meta.width), dtype=bool)
    analysis_mask = tumor & (~heart)
    bbox = _bbox_from_mask(analysis_mask, margin=max(0, int(bbox_margin)))
    y0, y1, x0, x1 = bbox
    analysis_mask_roi = analysis_mask[y0:y1, x0:x1]

    ref_frames = int(cfg.get("reference_frames", 50))
    runtime_max = int(cfg.get("runtime", {}).get("max_frames", -1))
    max_frames = int(args.max_frames if args.max_frames >= 0 else runtime_max)
    if max_frames > 0:
        ref_frames = min(ref_frames, max_frames)
    green_ref = representative_green_median(video_path, ref_frames)
    green_ref_roi = green_ref[y0:y1, x0:x1]

    baseline_cfg = copy.deepcopy(cfg)
    baseline_cfg.setdefault("green_preprocess", {})
    baseline_cfg.setdefault("vessel_seg", {})
    baseline_cfg.setdefault("qc", {})
    baseline_param = {
        "green_tophat_radius": int(baseline_cfg["green_preprocess"].get("tophat_radius", 0)),
        "green_gaussian_sigma": float(baseline_cfg["green_preprocess"].get("gaussian_sigma", baseline_cfg["vessel_seg"].get("blur_sigma", 1.2))),
        "threshold_method": str(baseline_cfg["vessel_seg"].get("threshold_method", "otsu")),
        "threshold_offset": float(baseline_cfg["vessel_seg"].get("threshold_offset", 0.0)),
        "use_frangi": bool(baseline_cfg["vessel_seg"].get("use_frangi", False)),
        "frangi_scale_min": int(baseline_cfg["vessel_seg"].get("frangi_scale_range", [1, 6])[0]),
        "frangi_scale_max": int(baseline_cfg["vessel_seg"].get("frangi_scale_range", [1, 6])[1]),
        "frangi_scale_step": int(baseline_cfg["vessel_seg"].get("frangi_scale_step", 1)),
        "close_radius": int(baseline_cfg["vessel_seg"].get("close_radius", 1)),
        "remove_small_holes": int(baseline_cfg["vessel_seg"].get("remove_small_holes", 0)),
        "remove_small_objects": int(baseline_cfg["vessel_seg"].get("remove_small_objects", 0)),
        "min_edge_length_px": int(baseline_cfg["qc"].get("min_edge_length_px", 5)),
    }

    tune_factor = max(1, int(tune_factor))
    green_tune = _downsample_image(green_ref_roi, tune_factor)
    analysis_tune = _downsample_mask(analysis_mask_roi, tune_factor)

    base_row, base_art = _evaluate(
        baseline_param,
        baseline_cfg,
        green_tune,
        analysis_tune,
        {
            "edge_count": 1.0,
            "components": 1.0,
            "skeleton_length_px": 1.0,
            "vessel_area_px": 1.0,
        },
    )
    baseline = {
        "edge_count": max(1.0, float(base_row["edge_count"])),
        "components": max(1.0, float(base_row["components"])),
        "skeleton_length_px": max(1.0, float(base_row["skeleton_length_px"])),
        "vessel_area_px": max(1.0, float(base_row["vessel_area_px"])),
        "median_edge_length": max(1.0, float(base_row["median_edge_length"])),
    }
    base_row, _ = _evaluate(baseline_param, baseline_cfg, green_tune, analysis_tune, baseline)
    base_row["stage"] = "baseline"

    full_before_row, full_before_art = _evaluate(baseline_param, baseline_cfg, green_ref_roi, analysis_mask_roi, baseline)
    before_vessel_full = _paste_to_full((meta.height, meta.width), bbox, full_before_art["vessel_mask"])
    before_skel_full = _paste_to_full((meta.height, meta.width), bbox, full_before_art["skeleton"])
    before_edge_full = _paste_to_full((meta.height, meta.width), bbox, full_before_art["edge_id_map"])
    before_node_full = _paste_to_full((meta.height, meta.width), bbox, full_before_art["node_map"])
    save_binary_mask_png(out_dir / "before_vessel_mask.png", before_vessel_full)
    save_binary_mask_png(out_dir / "before_skeleton.png", before_skel_full)
    save_edge_id_map(out_dir / "before_edge_id_map.png", before_edge_full, before_node_full, label_ids=True)

    rng = np.random.default_rng(int(seed))
    stage1_full = _stage1_candidates()
    if len(stage1_full) > stage1_budget:
        idx = rng.choice(len(stage1_full), size=stage1_budget, replace=False)
        stage1 = [stage1_full[int(i)] for i in idx]
    else:
        stage1 = stage1_full

    results: list[dict] = [base_row]
    cache: dict[str, dict] = {}
    results_csv = out_dir / "tuning_results.csv"
    cache_jsonl = out_dir / "cache_eval.jsonl"
    best_cfg_yaml = out_dir / "best_config.yaml"

    if args.resume and results_csv.exists():
        prev = pd.read_csv(results_csv)
        for _, r in prev.iterrows():
            row = r.to_dict()
            if "param_hash" in row and isinstance(row["param_hash"], str):
                cache[row["param_hash"]] = row
                results.append(row)

    def persist_partial() -> None:
        if not results:
            return
        out_df = pd.DataFrame(sorted(results, key=lambda x: float(x["score"]), reverse=True)).reset_index(drop=True)
        out_df.to_csv(results_csv, index=False)
        b = out_df.iloc[0].to_dict()
        b_param = {
            "green_tophat_radius": int(b["green_tophat_radius"]),
            "green_gaussian_sigma": float(b["green_gaussian_sigma"]),
            "threshold_method": str(b["threshold_method"]),
            "threshold_offset": float(b["threshold_offset"]),
            "use_frangi": bool(b["use_frangi"]),
            "frangi_scale_min": int(b["frangi_scale_min"]),
            "frangi_scale_max": int(b["frangi_scale_max"]),
            "frangi_scale_step": int(b["frangi_scale_step"]),
            "close_radius": int(b["close_radius"]),
            "remove_small_holes": int(b["remove_small_holes"]),
            "remove_small_objects": int(b["remove_small_objects"]),
            "min_edge_length_px": int(b["min_edge_length_px"]),
        }
        _dump_yaml(best_cfg_yaml, _set_tuned_params(cfg, b_param))

    def eval_with_progress(params: list[dict], stage_name: str) -> None:
        prog = tqdm(params, desc=stage_name, unit="combo")
        best = max((float(r["score"]) for r in results), default=float("-inf"))
        done = 0
        for p in prog:
            k = _param_key(p)
            if k in cache:
                continue
            t0 = time.perf_counter()
            row, _ = _evaluate(p, cfg, green_tune, analysis_tune, baseline)
            dt = time.perf_counter() - t0
            row["stage"] = stage_name
            row["param_hash"] = k
            cache[k] = row
            results.append(row)
            with cache_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            best = max(best, float(row["score"]))
            prog.set_postfix({"key": k[:8], "sec": f"{dt:.2f}", "best": f"{best:.4f}"})
            done += 1
            if done % 5 == 0:
                persist_partial()

    interrupted = False
    try:
        eval_with_progress(stage1, "stage1")

        stage1_rows = [r for r in results if r.get("stage") == "stage1"]
        stage1_rows = sorted(stage1_rows, key=lambda x: float(x["score"]))[: stage2_topk]
        stage2 = _stage2_expand(stage1_rows)
        eval_with_progress(stage2, "stage2")
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user. Saving partial results...")
    finally:
        persist_partial()

    results_sorted = sorted(results, key=lambda x: float(x["score"]), reverse=True)
    df = pd.DataFrame(results_sorted).reset_index(drop=True)
    df.to_csv(out_dir / "tuning_results.csv", index=False)

    best = df.iloc[0].to_dict()
    best_param = {
        "green_tophat_radius": int(best["green_tophat_radius"]),
        "green_gaussian_sigma": float(best["green_gaussian_sigma"]),
        "threshold_method": str(best["threshold_method"]),
        "threshold_offset": float(best["threshold_offset"]),
        "use_frangi": bool(best["use_frangi"]),
        "frangi_scale_min": int(best["frangi_scale_min"]),
        "frangi_scale_max": int(best["frangi_scale_max"]),
        "frangi_scale_step": int(best["frangi_scale_step"]),
        "close_radius": int(best["close_radius"]),
        "remove_small_holes": int(best["remove_small_holes"]),
        "remove_small_objects": int(best["remove_small_objects"]),
        "min_edge_length_px": int(best["min_edge_length_px"]),
    }
    tuned_cfg = _set_tuned_params(cfg, best_param)
    _dump_yaml(out_dir / "auto_tuned.yaml", tuned_cfg)

    after_row, after_art = _evaluate(best_param, tuned_cfg, green_ref_roi, analysis_mask_roi, baseline)
    after_vessel_full = _paste_to_full((meta.height, meta.width), bbox, after_art["vessel_mask"])
    after_skel_full = _paste_to_full((meta.height, meta.width), bbox, after_art["skeleton"])
    after_edge_full = _paste_to_full((meta.height, meta.width), bbox, after_art["edge_id_map"])
    after_node_full = _paste_to_full((meta.height, meta.width), bbox, after_art["node_map"])
    save_binary_mask_png(out_dir / "after_vessel_mask.png", after_vessel_full)
    save_binary_mask_png(out_dir / "after_skeleton.png", after_skel_full)
    save_edge_id_map(out_dir / "after_edge_id_map.png", after_edge_full, after_node_full, label_ids=True)

    summary = {
        "video": str(video_path),
        "tumor_mask": str(tumor_path),
        "heart_mask": str(heart_path) if heart_path else None,
        "analysis_mask_applied": True,
        "bbox_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "reference_frames_used": int(ref_frames),
        "tune_downsample": int(tune_factor),
        "n_evaluated": int(len(df)),
        "baseline": {
            "edge_count": int(full_before_row["edge_count"]),
            "tiny_edge_ratio": float(full_before_row["tiny_edge_ratio"]),
            "components": int(full_before_row["components"]),
            "skeleton_length_px": int(full_before_row["skeleton_length_px"]),
            "vessel_area_px": int(full_before_row["vessel_area_px"]),
            "score": float(full_before_row["score"]),
        },
        "best": {
            **best_param,
            "edge_count": int(after_row["edge_count"]),
            "tiny_edge_ratio": float(after_row["tiny_edge_ratio"]),
            "components": int(after_row["components"]),
            "skeleton_length_px": int(after_row["skeleton_length_px"]),
            "vessel_area_px": int(after_row["vessel_area_px"]),
            "score": float(after_row["score"]),
        },
    }
    with (out_dir / "tuning_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if interrupted:
        print("Saved partial outputs after interruption.")


if __name__ == "__main__":
    main()
