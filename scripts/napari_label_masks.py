from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from skimage.draw import polygon2mask

from fluo_flux.io import representative_green_median


def _configure_qt_backend() -> None:
    pyqt_plugins = Path(__file__).resolve().parent.parent / ".venv" / "lib" / "python3.12" / "site-packages" / "PyQt5" / "Qt5" / "plugins"
    platform_plugins = pyqt_plugins / "platforms"
    if platform_plugins.exists():
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platform_plugins)
    if pyqt_plugins.exists():
        os.environ["QT_PLUGIN_PATH"] = str(pyqt_plugins)
    if "WAYLAND_DISPLAY" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "wayland"


_configure_qt_backend()
import napari


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw tumor/heart masks in napari")
    p.add_argument("--video", required=True)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--reference_frames", type=int, default=50)
    return p.parse_args()


def _as_polygons(layer) -> list[np.ndarray]:
    polys = []
    for arr in layer.data:
        pts = np.asarray(arr)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        if pts.shape[1] > 2:
            pts = pts[:, -2:]
        polys.append(pts)
    return polys


def _polys_to_mask(polys: list[np.ndarray], shape_hw: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape_hw, dtype=bool)
    for poly in polys:
        out |= polygon2mask(shape_hw, poly)
    return out


def main() -> None:
    args = parse_args()
    video = Path(args.video)
    if not video.exists():
        raise FileNotFoundError(video)
    out_dir = Path(args.out_dir) if args.out_dir else video.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = representative_green_median(video, args.reference_frames)
    h, w = ref.shape

    viewer = napari.Viewer(title=f"Mask labeling: {video.name}")
    viewer.add_image(ref, name="GreenMedian", colormap="green")
    tumor_layer = viewer.add_shapes(name="Tumor", shape_type="polygon", edge_color="yellow", face_color="yellow", opacity=0.25)
    heart_layer = viewer.add_shapes(name="Heart", shape_type="polygon", edge_color="red", face_color="red", opacity=0.25)

    print("Draw polygons in Tumor layer (required), Heart layer (optional).")
    print("Close napari window to save masks.")
    napari.run()

    tumor_polys = _as_polygons(tumor_layer)
    heart_polys = _as_polygons(heart_layer)
    if not tumor_polys:
        raise RuntimeError("Tumor polygon is required.")

    tumor_mask = _polys_to_mask(tumor_polys, (h, w))
    heart_mask = _polys_to_mask(heart_polys, (h, w)) if heart_polys else None

    sample = video.stem
    tumor_path = out_dir / f"{sample}_tumor_mask.png"
    heart_path = out_dir / f"{sample}_heart_mask.png"
    roi_json = out_dir / f"{sample}_roi.json"

    if tumor_mask.shape != (h, w):
        raise RuntimeError("Tumor mask shape mismatch with video frame size.")
    cv2.imwrite(str(tumor_path), (tumor_mask.astype(np.uint8) * 255))

    if heart_mask is not None:
        if heart_mask.shape != (h, w):
            raise RuntimeError("Heart mask shape mismatch with video frame size.")
        cv2.imwrite(str(heart_path), (heart_mask.astype(np.uint8) * 255))

    data = {
        "video": str(video),
        "frame_shape": [h, w],
        "reference_frames": args.reference_frames,
        "tumor_polygons": [p.tolist() for p in tumor_polys],
        "heart_polygons": [p.tolist() for p in heart_polys],
        "tumor_mask_path": str(tumor_path),
        "heart_mask_path": str(heart_path) if heart_polys else None,
    }
    with roi_json.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved: {tumor_path}")
    if heart_polys:
        print(f"Saved: {heart_path}")
    print(f"Saved: {roi_json}")


if __name__ == "__main__":
    main()
