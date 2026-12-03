"""Signed Distance Field (SDF) computation and grayscale/bitmap rendering."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def mask_to_normalized_sdf(
    hi_mask: np.ndarray,
    target_size: int,
    trunc_px: float = 16.0,
) -> np.ndarray:
    """
    Compute sub-pixel accurate Signed Distance Field from a supersampled binary mask,
    downsample to `target_size x target_size`, and normalize to [-1.0, +1.0].
    """
    h_hi, _ = hi_mask.shape
    ss = h_hi / float(target_size)

    if not np.any(hi_mask):
        return np.full((target_size, target_size), -1.0, dtype=np.float32)

    dist_in = distance_transform_edt(hi_mask)
    dist_out = distance_transform_edt(~hi_mask)
    sdf_hi = (dist_in - 0.5) * hi_mask - (dist_out - 0.5) * (~hi_mask)
    sdf_hi = (sdf_hi / ss).astype(np.float32)

    if h_hi != target_size:
        ss_int = int(round(ss))
        sdf = sdf_hi.reshape(target_size, ss_int, target_size, ss_int).mean(axis=(1, 3))
    else:
        sdf = sdf_hi

    return np.clip(sdf / trunc_px, -1.0, 1.0).astype(np.float32)


def sdf_to_antialiased_gray(
    sdf: np.ndarray,
    trunc_px: float = 16.0,
    aa_width_px: float = 1.0,
) -> np.ndarray:
    """Convert normalized SDF [-1, 1] to anti-aliased grayscale [0=black ink, 255=white bg]."""
    px_dist = sdf * trunc_px / max(float(aa_width_px), 1e-4)
    alpha = np.clip(px_dist + 0.5, 0.0, 1.0)
    return ((1.0 - alpha) * 255.0).round().astype(np.uint8)


def sdf_to_bitmap_u8(
    sdf: np.ndarray,
    *,
    out_size: int = 256,
    binary: bool = False,
    trunc_px: float = 16.0,
    aa_width_px: float = 1.0,
) -> np.ndarray:
    """Convert normalized SDF [-1, 1] to white-bg black-ink uint8 bitmap at `out_size`."""
    arr = sdf.astype(np.float32)
    h, w = arr.shape[:2]
    scale = 1.0
    if out_size > 0 and (h != out_size or w != out_size):
        img_f = Image.fromarray(arr, mode="F").resize((out_size, out_size), Image.Resampling.BICUBIC)
        arr = np.asarray(img_f, dtype=np.float32)
        scale = float(out_size) / float(max(h, 1))
    if binary:
        return np.where(arr >= 0.0, 0, 255).astype(np.uint8)
    return sdf_to_antialiased_gray(arr, trunc_px=trunc_px * scale, aa_width_px=aa_width_px)
