from __future__ import annotations

import numpy as np
from scipy.ndimage import shift as ndi_shift
from skimage.registration import phase_cross_correlation


def estimate_shift_xy(
    reference_green: np.ndarray,
    current_green: np.ndarray,
    upsample_factor: int = 10,
) -> tuple[float, float]:
    shift_yx, _, _ = phase_cross_correlation(
        reference_green,
        current_green,
        upsample_factor=upsample_factor,
    )
    dy = float(shift_yx[0])
    dx = float(shift_yx[1])
    return dx, dy


def shift_mask_to_current_frame(mask_ref: np.ndarray, dx: float, dy: float) -> np.ndarray:
    shifted = ndi_shift(
        mask_ref.astype(np.uint8),
        shift=(-dy, -dx),
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    return shifted > 0
