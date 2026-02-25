from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.morphology import disk, white_tophat


def preprocess_red_channel(
    red: np.ndarray,
    gaussian_sigma: float,
    tophat_radius: int,
) -> np.ndarray:
    r = red.astype(np.float32)
    if gaussian_sigma > 0:
        r = gaussian_filter(r, sigma=gaussian_sigma)
    if tophat_radius > 0:
        r = np.asarray(white_tophat(r, footprint=disk(tophat_radius)), dtype=np.float32)
    return np.clip(r, 0, None)


def normalize_for_view(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)
    p1 = np.percentile(x, 1)
    p99 = np.percentile(x, 99)
    if p99 <= p1:
        return np.zeros_like(x, dtype=np.float32)
    y = (x - p1) / (p99 - p1)
    return np.clip(y, 0.0, 1.0)
