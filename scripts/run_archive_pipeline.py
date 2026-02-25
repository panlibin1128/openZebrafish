from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full archive workflow for one video")
    p.add_argument("--video", required=True, help="Input AVI path")
    p.add_argument("--config", default="configs/default.yaml", help="Config file path")
    p.add_argument("--flux_out", default="outputs_continue", help="Flux output root")
    p.add_argument("--rbc_out", default="outputs_rbc_full", help="RBC output root")
    p.add_argument("--metrics_out", default="outputs_metrics", help="Metrics output root")
    p.add_argument("--topk", type=int, default=5000, help="RBC global topK")
    p.add_argument("--max_frames", type=int, default=-1, help="Max frames for RBC detector")
    return p.parse_args()


def run_cmd(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _to_float(v: str | None, default: float = 0.0) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _to_int(v: str | None, default: int = 0) -> int:
    if v is None or v == "":
        return default
    try:
        return int(float(v))
    except ValueError:
        return default


def _to_bool(v: str | None, default: bool = False) -> bool:
    if v is None:
        return default
    s = v.strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    return default


def _frame_idx_from_name(frame_name: str | None) -> int:
    if not frame_name:
        return 0
    parts = frame_name.split("_")
    if len(parts) < 2:
        return 0
    return _to_int(parts[1], 0)


def compute_metrics(rbc_csv: Path, flux_frame_csv: Path, flux_edge_csv: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    flux_sum_by_frame: dict[int, float] = {}
    edge_obs_by_frame: dict[int, int] = {}
    with flux_frame_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = _to_int(row.get("frame"), 0)
            net = _to_float(row.get("Net"), 0.0)
            flux_sum_by_frame[frame_idx] = flux_sum_by_frame.get(frame_idx, 0.0) + net
            edge_obs_by_frame[frame_idx] = edge_obs_by_frame.get(frame_idx, 0) + 1

    valid_rbc_count = 0
    rbc_activity_by_frame: dict[int, float] = {}
    with rbc_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = _to_int(row.get("frame_idx"), _frame_idx_from_name(row.get("frame")))
            is_static = _to_bool(row.get("is_static_suppressed"), False)
            vessel_overlap = _to_float(row.get("vessel_overlap"), 0.0)
            angle_diff = _to_float(row.get("angle_diff_deg"), 0.0)
            score_total = _to_float(row.get("score_total"), _to_float(row.get("score"), 0.0))

            if (not is_static) and vessel_overlap >= 0.2 and angle_diff <= 40.0:
                valid_rbc_count += 1
                rbc_activity_by_frame[frame_idx] = rbc_activity_by_frame.get(frame_idx, 0.0) + score_total

    vessel_length_total_ok = 0.0
    with flux_edge_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row.get("qc_flag", "")).strip() == "ok":
                vessel_length_total_ok += _to_float(row.get("edge_length_px"), 0.0)

    frame_ids = sorted(flux_sum_by_frame.keys())
    frame_rows: list[dict[str, str | int | float]] = []
    ratios: list[float] = []
    for frame_idx in frame_ids:
        flux_sum = flux_sum_by_frame.get(frame_idx, 0.0)
        rbc_sum = rbc_activity_by_frame.get(frame_idx, 0.0)
        ratio = rbc_sum / max(flux_sum, 1e-9)
        ratios.append(ratio)
        frame_rows.append(
            {
                "frame_idx": frame_idx,
                "flux_net_sum": flux_sum,
                "edge_obs": edge_obs_by_frame.get(frame_idx, 0),
                "rbc_activity_sum": rbc_sum,
                "coupling_ratio_frame": ratio,
            }
        )

    frames_n = len(frame_ids)
    primary_mean = sum(ratios) / max(len(ratios), 1)
    ratios_sorted = sorted(ratios)
    if not ratios_sorted:
        primary_median = 0.0
    elif len(ratios_sorted) % 2 == 1:
        primary_median = ratios_sorted[len(ratios_sorted) // 2]
    else:
        mid = len(ratios_sorted) // 2
        primary_median = 0.5 * (ratios_sorted[mid - 1] + ratios_sorted[mid])

    secondary = valid_rbc_count / max(vessel_length_total_ok * max(frames_n, 1), 1e-9)

    metrics = {
        "definitions": {
            "primary_metric_name": "rbc_vessel_coupling_index",
            "primary_formula": "mean_over_frames(sum_valid_rbc_score_total(frame)/sum_edge_net_flux(frame))",
            "valid_rbc_rule": "not static_suppressed AND vessel_overlap>=0.2 AND angle_diff_deg<=40.0",
            "secondary_metric_name": "rbc_density_on_vessels",
            "secondary_formula": "valid_rbc_count_total/(total_ok_vessel_length_px*n_frames)",
        },
        "values": {
            "rbc_vessel_coupling_index_mean": primary_mean,
            "rbc_vessel_coupling_index_median": primary_median,
            "rbc_density_on_vessels": secondary,
        },
        "counts": {
            "frames": frames_n,
            "valid_rbc_count_total": valid_rbc_count,
            "vessel_length_total_ok_px": vessel_length_total_ok,
        },
        "sources": {
            "rbc_csv": str(rbc_csv),
            "flux_frame_csv": str(flux_frame_csv),
            "flux_edge_csv": str(flux_edge_csv),
        },
    }

    frame_csv = out_dir / "frame_level_coupling.csv"
    with frame_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["frame_idx", "flux_net_sum", "edge_obs", "rbc_activity_sum", "coupling_ratio_frame"],
        )
        writer.writeheader()
        writer.writerows(frame_rows)

    (out_dir / "final_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "METRICS_LOCKED.md").write_text(
        "\n".join(
            [
                "# Locked Metrics",
                "",
                f"- Primary (mean): {primary_mean}",
                f"- Primary (median): {primary_median}",
                f"- Secondary: {secondary}",
                "",
                "Rule: not static_suppressed AND vessel_overlap>=0.2 AND angle_diff_deg<=40.0",
            ]
        ),
        encoding="utf-8",
    )

    print("Saved:", out_dir / "final_metrics.json")


def main() -> None:
    args = parse_args()
    video = Path(args.video)
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")

    sample = video.stem
    tumor_mask = video.with_name(f"{sample}_tumor_mask.png")
    if not tumor_mask.exists():
        raise FileNotFoundError(f"Missing tumor mask: {tumor_mask}")

    flux_root = Path(args.flux_out)
    rbc_root = Path(args.rbc_out)
    metrics_root = Path(args.metrics_out)

    flux_out = flux_root / sample
    rbc_out = rbc_root / f"{sample}_red_annotated_motion_v3_recall_full"
    metrics_out = metrics_root / sample

    run_cmd(
        [
            "python",
            "-m",
            "fluo_flux",
            "--video",
            str(video),
            "--out",
            str(flux_root),
            "--config",
            str(args.config),
        ]
    )

    run_cmd(
        [
            "python",
            "scripts/detect_rbc_candidates.py",
            "--video",
            str(video),
            "--config",
            str(args.config),
            "--out",
            str(rbc_out),
            "--max_frames",
            str(int(args.max_frames)),
            "--use_analysis_mask",
            "true",
            "--topk",
            str(int(args.topk)),
        ]
    )

    compute_metrics(
        rbc_csv=rbc_out / f"rbc_candidates_top{int(args.topk)}.csv",
        flux_frame_csv=flux_out / "edge_flux_per_frame.csv",
        flux_edge_csv=flux_out / "edge_flux_summary.csv",
        out_dir=metrics_out,
    )


if __name__ == "__main__":
    main()
