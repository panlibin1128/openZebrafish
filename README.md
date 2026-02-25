# fluo_flux

Reproducible CPU-only Python pipeline for batch processing dual-channel fluorescence AVI videos.

- Green channel: vessel structure
- Red channel: blood-flow streak signal
- Output: edge-level flux proxy with QC assets

## Features

- Recursive `.avi` scan.
- Sample-wise mask pairing:
  - `<sample>_tumor_mask.png` (required)
  - `<sample>_heart_mask.png` (optional)
- Full-frame processing (no analysis frame skipping).
- Drift correction by `phase_cross_correlation` on green channel.
- Quantification-safe strategy: shift ROI masks (nearest-neighbor), do not warp intensity.
- Global vessel graph edge extraction on reference map.
- Vessel graph is built only inside `analysis_mask = tumor_mask & ~heart_mask`.
- Adaptive edge ROI from distance transform radius.
- Local ring background subtraction.
- Parallel sample processing with `ProcessPoolExecutor`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

For napari labeling:

```bash
pip install -e .[napari]
```

## CLI

```bash
python -m fluo_flux --in data/raw --out outputs --config configs/default.yaml --workers 8
```

Single-video mode (skip recursive scan):

```bash
python -m fluo_flux --video /path/to/1.avi --out outputs --config configs/default.yaml --workers 1 --max_frames 10
```

Recursive scan with include filter:

```bash
python -m fluo_flux --in . --include "1.avi" --out outputs --config configs/default.yaml --workers 1 --max_frames 10
```

Quick mode for parameter tuning:

```bash
python -m fluo_flux --in data/raw --out outputs --config configs/default.yaml --workers 8 --max_frames 1000
```

## Input Naming

For `sample.avi`, put masks beside it:

- `sample_tumor_mask.png` (required)
- `sample_heart_mask.png` (optional)

Graph construction behavior:

- `analysis_mask = tumor_mask & (~heart_mask)` when heart mask exists.
- If heart mask is absent, analysis mask is tumor mask only.
- Vessel segmentation is cropped by `analysis_mask` before skeleton/edge split, so heart-region vessels are excluded from `edge_flux_summary.csv` and edge ID maps.

## Outputs

Per sample:

- `outputs/<sample_id>/edge_flux_summary.csv`
- `outputs/<sample_id>/edge_flux_per_frame.csv`
- `outputs/<sample_id>/registration_shifts.csv`
- `outputs/<sample_id>/timing.json`
- `outputs/<sample_id>/vessel_graph.npz`
- `outputs/<sample_id>/vessel_mask.png`
- `outputs/<sample_id>/skeleton.png`
- `outputs/<sample_id>/edge_id_map.png`
- `outputs/<sample_id>/qc_overlay.mp4`

Global:

- `outputs/all_samples_edges_summary.csv`
- `outputs/master_results.csv`

Main metric: `flux_per_second_per_length`.

## Napari Mask Labeling

```bash
python scripts/napari_label_masks.py --video path/to/sample.avi --out_dir masks
```

Workflow:

1. Script builds representative green median frame.
2. Draw polygons in layer `Tumor` (required).
3. Draw polygons in layer `Heart` (optional).
4. Close napari window to save:
   - `<sample>_tumor_mask.png`
   - `<sample>_heart_mask.png` (if drawn)
   - `<sample>_roi.json`

## Fixed End-to-End Archive Flow (Recommended)

After mask labeling is done for a video, run one command to execute:

1. edge-level flux pipeline,
2. RBC high-recall detection,
3. primary/secondary metric locking.

```bash
python scripts/run_archive_pipeline.py --video 2.avi --config configs/default.yaml --flux_out outputs_continue --rbc_out outputs_rbc_full --metrics_out outputs_metrics --topk 5000 --max_frames -1
```

Outputs for sample `2`:

- Flux: `outputs_continue/2/`
- RBC: `outputs_rbc_full/2_red_annotated_motion_v3_recall_full/`
- Metrics:
  - `outputs_metrics/2/final_metrics.json`
  - `outputs_metrics/2/frame_level_coupling.csv`
  - `outputs_metrics/2/METRICS_LOCKED.md`

## Config

Defaults in `configs/default.yaml` include:

- `reference_frames: 50`
- `runtime.max_frames: -1` (full run; set positive for quick mode)
- `registration.max_shift_px: 20`
- `roi_adaptive.r_min: 2`
- `roi_adaptive.r_max: 12`
- `roi_adaptive.safety_factor: 1.2`

## Cache and Timing

- Vessel graph cache key includes video file stats and vessel-related config.
- On cache hit, graph build is skipped and `vessel_graph.npz` is reused.
- `timing.json` includes:
  - `read_frames_time`
  - `registration_time`
  - `flux_time`
  - `qc_render_time`

See `docs/requirements.md` and `docs/methods.md` for detailed definitions.

## Auto-Tune Vessel Graph

Auto-tune only vessel graph parameters (green preprocess + segmentation + morphology + tiny-edge threshold) using analysis-mask-cropped graph metrics.

```bash
python scripts/auto_tune_vessel.py --video 1.avi --config configs/default.yaml --out outputs_tune --max_frames 200
```

Useful options:

```bash
python scripts/auto_tune_vessel.py --video 1.avi --config configs/default.yaml --out outputs_tune --max_frames 200 --stage1_budget 60 --stage2_topk 5 --bbox_margin 20 --resume --seed 0
```

Outputs:

- `outputs_tune/auto_tuned.yaml`
- `outputs_tune/tuning_results.csv`
- `outputs_tune/tuning_summary.json`
- `outputs_tune/before_vessel_mask.png`, `before_skeleton.png`, `before_edge_id_map.png`
- `outputs_tune/after_vessel_mask.png`, `after_skeleton.png`, `after_edge_id_map.png`
- `outputs_tune/cache_eval.jsonl` (per-combo cached rows for resume)
- `outputs_tune/best_config.yaml` (best-so-far config, updated during run)

Metric interpretation:

- Lower `edge_count`, `components`, and `tiny_edge_ratio` indicates less fragmentation.
- `skeleton_length_px` should remain reasonably high to avoid over-pruning vessels.
- `vessel_area_px` is constrained relative to baseline to avoid noisy over-segmentation or collapse.
- Lower `score` is better.

Performance notes:

- Auto-tune evaluates in analysis-mask bounding box (`tune.bbox_margin` controls margin) for speed.
- Search can run on downsampled ROI (`tune.tune_downsample`) while before/after QC outputs are pasted back to full-frame coordinates.
- Ctrl+C is supported: partial `tuning_results.csv` and `best_config.yaml` are saved.
