"""Signed Distance Field (SDF) computation and grayscale/bitmap rendering."""

from __future__ import annotations

import cv2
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
    if hi_mask.ndim != 2:
        raise ValueError(f"hi_mask must be 2D, got shape {hi_mask.shape}")
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")
    if trunc_px <= 0.0:
        raise ValueError(f"trunc_px must be positive, got {trunc_px}")

    h_hi, w_hi = hi_mask.shape
    mask_bool = hi_mask.astype(bool, copy=False)
    ss = h_hi / float(target_size)

    if not np.any(mask_bool):
        return np.full((target_size, target_size), -1.0, dtype=np.float32)

    dist_in = distance_transform_edt(mask_bool)
    dist_out = distance_transform_edt(~mask_bool)
    sdf_hi = (dist_in - 0.5) * mask_bool - (dist_out - 0.5) * (~mask_bool)
    sdf_hi = (sdf_hi / ss).astype(np.float32)

    if h_hi == target_size and w_hi == target_size:
        sdf = sdf_hi
    elif h_hi == w_hi and h_hi > target_size and (h_hi % target_size == 0):
        ss_int = h_hi // target_size
        sdf = sdf_hi.reshape(target_size, ss_int, target_size, ss_int).mean(axis=(1, 3))
    else:
        interp = cv2.INTER_AREA if (h_hi > target_size or w_hi > target_size) else cv2.INTER_LINEAR
        sdf = cv2.resize(sdf_hi, (target_size, target_size), interpolation=interp)

    return np.clip(sdf / float(trunc_px), -1.0, 1.0).astype(np.float32)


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
