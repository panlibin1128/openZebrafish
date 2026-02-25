# fluo_flux Requirements

## Scope

- Input video: `.avi`, recursive scan under input root.
- Mask pairing by sample stem:
  - `<sample>.avi` -> `<sample>_tumor_mask.png` (required)
  - `<sample>.avi` -> `<sample>_heart_mask.png` (optional)
- Process all frames (no frame skipping for analysis).

## Core Method

- Drift correction enabled.
- Registration source: green channel.
- Reference frame: median of first `reference_frames` green frames (default `50`).
- Frame shift estimation: `skimage.registration.phase_cross_correlation`.
- Intensity safety rule: do not warp image intensity for quantification.
- Integration rule: shift ROI masks by inverse shift into current frame using nearest-neighbor.

## Vessel Graph and Edge Definition

- Build global vessel map from representative green image.
- Build graph only inside analysis mask:
  - `analysis_mask = tumor_mask & (~heart_mask)` when heart mask exists.
  - `analysis_mask = tumor_mask` when heart mask is absent.
- Skeletonize vessel map.
- Edge = segment between branch/end nodes in global skeleton.
- Heart-region vessels are excluded from graph/edges entirely.
- Per-frame integration domain:
  - `ROI_edge_shifted ∩ tumor_mask_shifted ∩ ~heart_mask_shifted`.

## Adaptive ROI and Background

- Local radius source: `distance_transform_edt(vessel_mask)` sampled on skeleton.
- `r_edge = clip(median(local_radius), [r_min, r_max]) * safety_factor`.
- Defaults:
  - `r_min = 2`
  - `r_max = 12`
  - `safety_factor = 1.2`
- Edge ROI: dilation of edge centerline with disk radius `r_edge`.

- Background ring:
  - `bg_ring = dilate(ROI, r2) - dilate(ROI, r1)`
  - Background estimate: median intensity in `bg_ring`
  - `B = b * area(ROI)`
  - `Net = max(0, S - B)`

## Red Channel Preprocessing

- Light denoising (Gaussian).
- White top-hat background removal.
- Parameters configurable in `configs/default.yaml`.

## Outputs

- Per-sample folder: `outputs/<sample_id>/`
  - `edge_flux_summary.csv`
  - `edge_flux_per_frame.csv`
  - `registration_shifts.csv`
  - `timing.json`
  - `vessel_graph.npz`
  - `vessel_mask.png`
  - `skeleton.png`
  - `edge_id_map.png`
  - `qc_overlay.mp4`
- Global merged tables:
  - `outputs/all_samples_edges_summary.csv`
  - `outputs/master_results.csv`

## Required Metrics and QC Fields

- Main metric: `flux_per_second_per_length`.
- Additional metrics:
  - `flux_sum`
  - `flux_per_second`
  - `edge_length_px`
  - `roi_area_px`
  - `r_edge_px`
  - `qc_flag`

- QC flags include:
  - `edge_too_short`
  - `roi_area_too_small`
  - `flux_near_zero`
  - `registration_shift_exceed_max`

## CLI

```bash
python -m fluo_flux --in data/raw --out outputs --config configs/default.yaml --workers 8
```

Single-video mode:

```bash
python -m fluo_flux --video /path/to/sample.avi --out outputs --config configs/default.yaml --workers 1
```

Recursive scan with include filter:

```bash
python -m fluo_flux --in data/raw --include "1.avi" --out outputs --config configs/default.yaml --workers 1
```

Quick mode:

```bash
python -m fluo_flux --in data/raw --out outputs --config configs/default.yaml --workers 8 --max_frames 1000
```

- Config fallback: `runtime.max_frames` (`-1` means full video)

## Napari ROI Label Script

- Script: `scripts/napari_label_masks.py`
- Inputs:
  - `--video path/to/sample.avi`
  - `--out_dir masks/` (optional, default: same folder as video)
- Behavior:
  - Build green median representative image from first N frames.
  - User draws polygons on `Tumor` (required) and `Heart` (optional) layers.
- On window close, script saves:
  - `<sample>_tumor_mask.png`
  - `<sample>_heart_mask.png` (if drawn)
  - `<sample>_roi.json` with polygon vertices.

## Auto-Tuning (Vessel Graph Only)

- Script: `scripts/auto_tune_vessel.py`
- Scope: only green-vessel graph related parameters (no flux/red/registration tuning)
- Recommended command:

```bash
python scripts/auto_tune_vessel.py --video 1.avi --config configs/default.yaml --out outputs_tune --max_frames 200
```

Recommended fast search options:

```bash
python scripts/auto_tune_vessel.py --video 1.avi --config configs/default.yaml --out outputs_tune --max_frames 200 --stage1_budget 60 --stage2_topk 5 --bbox_margin 20 --resume --seed 0
```

- Outputs:
  - `auto_tuned.yaml` (drop-in config for main pipeline)
  - `tuning_results.csv` (all raw metrics + score for each parameter set)
  - `cache_eval.jsonl` (resume cache)
  - `best_config.yaml` (best-so-far checkpoint)
  - `before_*` and `after_*` QC images (`vessel_mask`, `skeleton`, `edge_id_map`)

- Scoring objective (no GT):
  - penalize `edge_count`, `components`, `tiny_edge_ratio`
  - reward `skeleton_length_px`
  - strongly penalize `vessel_area_px` outside baseline-relative range

- Runtime behavior:
  - Search runs inside analysis-mask bounding box for speed.
  - Evaluation can use downsampled ROI (`tune.tune_downsample`) but before/after QC is exported in full-frame coordinates.
